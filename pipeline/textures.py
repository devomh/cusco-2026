"""Fetch public-domain (CC0) materials and sky from Poly Haven, sized and toned for the web."""
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from build import OUT, RAW

TEXTURES = RAW / "textures"
# name -> (asset, mean colour to shift the photo towards)
MATERIALS = {
    "stone": ("medieval_blocks_03", (126, 112, 102)),
    "smooth": ("stone_pavers", (138, 123, 111)),
    "plaster": ("white_plaster_02", (226, 220, 206)),
    "wood": ("dark_wood", (170, 165, 160)),  # tinted per building in arcade.py
    "tile": ("white_plaster_rough_01", (200, 200, 200)),
    "paving": ("rock_tile_floor", (98, 94, 90)),
    "grass": ("leafy_grass", (90, 118, 44)),
    "bark": ("bark_brown_02", (92, 76, 62)),
}
SKY = "kloofendal_48d_partly_cloudy_puresky"


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "world-builder/0.1"}), timeout=90).read()


def material(item):
    name, (asset, mean) = item
    files = json.loads(get(f"https://api.polyhaven.com/files/{asset}"))
    colour = np.asarray(Image.open(io.BytesIO(get(files["Diffuse"]["1k"]["jpg"]["url"]))).convert("RGB"), float)
    if name == "wood":  # only the grain: the colour comes from each building
        light = colour.mean(2, keepdims=True)
        colour = np.repeat((light / light.mean()) ** 0.45, 3, axis=2)
    if name == "plaster":  # fresh whitewash, without the big stains
        colour = colour.mean((0, 1)) + (colour - colour.mean((0, 1))) * 0.4
    colour = colour / colour.mean((0, 1)) * mean  # keep the grain, change the overall colour
    Image.fromarray(colour.clip(0, 255).astype(np.uint8)).save(TEXTURES / f"{name}.jpg", quality=88)
    normal = Image.open(io.BytesIO(get(files["nor_gl"]["1k"]["jpg"]["url"]))).convert("RGB")
    normal.save(TEXTURES / f"{name}_normal.jpg", quality=90)
    return name


def save_drawn(name, colour, height, strength):
    """A drawn texture: colour picture plus a normal map made from its height."""
    dy, dx = np.gradient(np.pad(height, 1, mode="wrap"))
    dx, dy = dx[1:-1, 1:-1] * strength, dy[1:-1, 1:-1] * strength
    n = np.dstack([-dx, dy, np.ones_like(dx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray(colour.clip(0, 255).astype(np.uint8)).save(TEXTURES / f"{name}.jpg", quality=88)
    Image.fromarray(((n + 1) * 127.5).astype(np.uint8)).save(TEXTURES / f"{name}_normal.jpg", quality=90)


def speckle(random, size, scale):
    """Smooth noise that repeats at the edges."""
    f = np.fft.fft2(random.normal(size=(size, size)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size)))
    out = np.real(np.fft.ifft2(f * np.exp(-((k * scale) ** 2) * 20)))
    return out / out.std()


def stones(name, rows, columns, palette, shares, joint, bond, seed, size=1024, vary=0.07, mortar=(70, 64, 58)):
    """Paving seen in photos of the plaza: rows of stones, each one colour from the palette."""
    random = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    row = np.floor(y * rows).astype(int)
    shifted = (x * columns + (row % 2) * bond) % columns
    column = np.floor(shifted).astype(int)
    pick = random.choice(len(palette), p=shares, size=(rows, columns))[row, column]
    light = random.normal(1, vary, (rows, columns))[row, column]
    edge = np.minimum(np.minimum(y * rows % 1, 1 - y * rows % 1) / rows, np.minimum(shifted % 1, 1 - shifted % 1) / columns) * size
    gap = np.clip((edge - joint * 0.4) / joint, 0, 1)
    grain, fine = speckle(random, size, 6), random.normal(size=(size, size))
    colour = np.array(palette, float)[pick] * (light * (1 + 0.05 * grain + 0.035 * fine))[..., None]
    colour = colour * gap[..., None] + np.array(mortar) * (1 - gap[..., None])
    save_drawn(name, colour, np.sqrt(gap) * 5 + grain * 0.35 + random.normal(0, 0.5, (rows, columns))[row, column] * gap, 0.5)
    return name


def andesite(name="andesite", size=1024):
    """The Cathedral's stone from close by: fine grain, small pits, faint marks of the chisel. Pale: tints give the colour."""
    random = np.random.default_rng(61)
    broad, middle, small, fine = (speckle(random, size, k) for k in (34, 9, 2.6, 0.9))
    pits = np.clip(speckle(random, size, 1.7) - 1.55, 0, 1) + np.clip(speckle(random, size, 3.4) - 2.1, 0, 1) * 1.3
    marks = np.real(np.fft.ifft2(np.fft.fft2(random.normal(size=(size, size))) * np.exp(-((np.fft.fftfreq(size)[:, None] * 34) ** 2 + (np.fft.fftfreq(size)[None] * 2.6) ** 2) * 20)))
    marks /= marks.std()
    light = 1 + 0.018 * broad + 0.028 * middle + 0.026 * small + 0.03 * fine + 0.014 * marks - 0.2 * pits
    warm = 0.012 * speckle(random, size, 14)
    colour = np.dstack([light * (1 + warm), light, light * (1 - warm)]) * 205
    save_drawn(name, colour, 1.1 * small + 0.5 * fine + 0.8 * middle + 0.5 * marks - 4.0 * pits, 0.3)
    return name


def cobbles(name="cobble", size=512, across=13):
    """Rounded river stones set in earth, as on the ramp and in the courts beside the Cathedral."""
    random = np.random.default_rng(15)
    i, j = np.mgrid[0:across, 0:across]
    centre = (np.stack([i.ravel(), j.ravel()], 1) + random.uniform(0.15, 0.85, (across**2, 2))) / across
    tiled = np.concatenate([centre + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    y, x = np.mgrid[0:size, 0:size] / size
    away, which = cKDTree(tiled).query(np.stack([y.ravel(), x.ravel()], 1), k=2)
    gap = np.clip((away[:, 1] - away[:, 0]).reshape(size, size) * across / 0.45, 0, 1)
    tones = np.array([(150, 141, 122), (134, 128, 116), (160, 148, 126), (120, 116, 110)], float)[random.integers(0, 4, across**2)] * random.normal(1, 0.06, (across**2, 1))
    colour = tones[which[:, 0].reshape(size, size) % across**2] * (0.72 + 0.28 * np.sqrt(gap))[..., None] * (1 + 0.04 * speckle(random, size, 4))[..., None]
    earth = np.clip(gap * 4, 0, 1)[..., None]
    save_drawn(name, colour * earth + np.array([92, 86, 68]) * (1 - earth), np.sqrt(gap) * 9, 0.6)


def masonry(name, across, tones, joint, seed, size=1024, squash=1.35, mortar=(66, 58, 50), swell=10.0, settle=6):
    """Stones of all shapes fitted together. Wide joints make field stone in mortar, hairlines make Inca walls."""
    random = np.random.default_rng(seed)
    down = max(2, round(across * squash))
    i, j = np.mgrid[0:down, 0:across]
    centre = np.stack([(i.ravel() + random.uniform(0.2, 0.8, down * across)) / down, (j.ravel() + (i.ravel() % 2) * 0.5 + random.uniform(0.1, 0.9, down * across)) / across % 1], 1)
    y, x = np.mgrid[0:size, 0:size] / size
    pixels = np.stack([y.ravel() * squash, x.ravel()], 1)
    around = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    for step in range(settle + 1):
        tiled = np.concatenate([(centre + o) * [squash, 1] for o in around])
        away, which = cKDTree(tiled).query(pixels if step == settle else pixels[::7], k=2)
        if step < settle:  # even out the sizes a little
            owner = which[:, 0]
            total = np.stack([np.bincount(owner, pixels[::7, k], len(tiled)) for k in (0, 1)], 1)
            count = np.bincount(owner, minlength=len(tiled))[:, None]
            moved = np.where(count > 0, total / np.maximum(count, 1), tiled) / [squash, 1]
            middle = around.index((0, 0)) * len(centre)
            centre = 0.55 * centre + 0.45 * moved[middle : middle + len(centre)]
    owner = which[:, 0].reshape(size, size) % len(centre)
    depth = np.clip((away[:, 1] - away[:, 0]).reshape(size, size) * across / joint, 0, 1)
    face = np.sqrt(np.clip((away[:, 1] - away[:, 0]).reshape(size, size) * across / 0.4, 0, 1))
    tone = np.array(tones, float)[random.integers(0, len(tones), len(centre))] * random.normal(1, 0.05, (len(centre), 1))
    grain, fine = speckle(random, size, 7), random.normal(size=(size, size))
    colour = tone[owner] * (0.82 + 0.18 * face + 0.05 * grain + 0.035 * fine)[..., None]
    save_drawn(name, colour * depth[..., None] + np.array(mortar) * (1 - depth[..., None]), face * swell + depth * 3 + grain * 0.4, 0.5)


def ashlar(name="inca", size=1024, rows=7, seed=41):
    """Fine Inca coursing as on Loreto: level rows, sunken joints, faces that swell a little."""
    random = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    edges = np.concatenate([[0], np.cumsum(random.uniform(0.8, 1.2, rows))])
    edges /= edges[-1]
    row = np.clip(np.searchsorted(edges, y[:, 0], side="right") - 1, 0, rows - 1)
    gap, tone = np.zeros((size, size)), np.zeros((size, size, 3))
    tones = np.array([(120, 104, 95), (108, 96, 90), (128, 110, 98), (102, 92, 87)], float)
    for r in range(rows):
        lines = np.flatnonzero(row == r)
        joints = np.concatenate([[0], np.cumsum(random.uniform(0.7, 1.35, 5))])
        joints = joints / joints[-1] + random.random()
        shifted = (x[0] - joints[0]) % 1 + joints[0]
        k = np.searchsorted(joints, shifted, side="right") - 1
        side = np.minimum(shifted - joints[k], joints[k + 1] - shifted)
        rise = np.minimum(y[lines, 0] - edges[r], edges[r + 1] - y[lines, 0])
        gap[lines] = np.minimum(side[None], rise[:, None]) * size
        tone[lines] = (tones[random.integers(0, 4, 5)] * random.normal(1, 0.045, (5, 1)))[k][None]
    grain, fine = speckle(random, size, 6), random.normal(size=(size, size))
    face, depth = np.sqrt(np.clip(gap / 26, 0, 1)), np.clip(gap / 2.5, 0, 1)
    colour = tone * (0.84 + 0.16 * face + 0.05 * grain + 0.035 * fine)[..., None]
    save_drawn(name, colour * (0.45 + 0.55 * depth)[..., None], face * 7 + depth * 2 + grain * 0.4, 0.5)


def roof_tiles(name="roof", size=512, pans=10, courses=6):
    """Clay barrel tiles seen square on: ridges running down the slope, each row overlapping the next."""
    random = np.random.default_rng(43)
    y, x = np.mgrid[0:size, 0:size] / size
    pan, course = np.floor(x * pans).astype(int), np.floor(y * courses).astype(int)
    round_ = np.sin((x * pans % 1) * np.pi)
    lap = y * courses % 1
    shade = random.uniform(0.72, 1.12, (courses, pans))[course, pan]
    warm = random.normal(0, 7, (courses, pans))[course, pan]
    grain = speckle(random, size, 5)
    colour = np.dstack([172 + warm, 122 + warm * 0.3, 98 - warm * 0.2]) * (shade * (0.5 + 0.5 * round_**0.7) * (1 - 0.3 * np.exp(-(lap / 0.07) ** 2)) * (1 + 0.06 * grain))[..., None]
    save_drawn(name, colour, round_**0.8 * 10 - lap * 3 + grain * 0.5, 0.55)


def shops(size=512):
    """Four shop interiors seen through glass: textiles, a restaurant, jewellery and a dim passage."""
    random = np.random.default_rng(31)
    sheet = Image.new("RGB", (size * 4, size))
    for k, back in enumerate([(62, 46, 34), (70, 44, 26), (48, 40, 32), (30, 26, 24)]):
        y, x = np.mgrid[0:size, 0:size] / size
        glow = sum(np.exp(-(((x - a) / 0.16) ** 2 + ((y - 0.12) / 0.3) ** 2)) for a in (0.2, 0.5, 0.8))
        room = np.array(back, float) * (0.6 + (1.7 if k < 3 else 0.5) * glow)[..., None] * [1, 0.95, 0.85]
        image = Image.fromarray(room.clip(0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        if k == 0:  # hanging ponchos and folded cloth
            for i in range(9):
                a, wide = i * size / 9 + 6, size / 9 - 12
                for row in range(14):
                    colour = [(150, 40, 44), (190, 120, 44), (52, 84, 112), (112, 46, 92), (206, 186, 150), (60, 96, 66)][random.integers(6)]
                    draw.rectangle([a, 90 + row * 17, a + wide, 105 + row * 17], fill=tuple(int(c * random.uniform(0.6, 0.9)) for c in colour))
            for row in range(3):
                for i in range(12):
                    draw.rectangle([i * 43 + 3, 356 + row * 48, i * 43 + 38, 396 + row * 48], fill=tuple(int(c) for c in random.integers(50, 170, 3) * [1, 0.75, 0.6]))
        elif k == 1:  # tables and lamps
            for a in (70, 210, 350, 480):
                draw.ellipse([a - 18, 100, a + 18, 136], fill=(255, 214, 140))
                draw.rectangle([a - 52, 350, a + 40, 362], fill=(206, 190, 160))
                draw.rectangle([a - 10, 362, a, 480], fill=(44, 28, 18))
                draw.rectangle([a - 62, 300, a - 52, 480], fill=(84, 48, 26))
            draw.rectangle([0, 200, size, 212], fill=(96, 58, 30))
        elif k == 2:  # lit shelves
            for row in range(4):
                draw.rectangle([20, 150 + row * 86, size - 20, 156 + row * 86], fill=(214, 190, 140))
                for i in range(16):
                    a, tall = 28 + i * 30, random.integers(14, 54)
                    draw.rectangle([a, 150 + row * 86 - tall, a + 16, 149 + row * 86], fill=tuple(int(c) for c in random.integers(90, 210, 3) * [1, 0.88, 0.62]))
        sheet.paste(image, (k * size, 0))
    sheet.save(TEXTURES / "shop.jpg", quality=86)


def leaves(name="leaves", size=512, base=(88, 104, 52), count=420):
    """A clump of small leaves (or petals) on a transparent background."""
    random = np.random.default_rng(3)
    image = Image.new("RGBA", (size * 2, size * 2), (*(int(c * 0.8) for c in base), 0))
    draw = ImageDraw.Draw(image)
    for i in range(count):
        r, a = size * 0.86 * np.sqrt(random.random()), random.random() * 2 * np.pi
        x, y, turn = size + r * np.cos(a), size + r * np.sin(a), random.random() * np.pi
        t = np.linspace(0, 2 * np.pi, 14)
        long, wide = random.uniform(38, 60), random.uniform(13, 20)
        px, py = long * np.cos(t), wide * np.sin(t)
        green = np.array(base) * (0.55 + 0.75 * i / count) * random.uniform(0.85, 1.15)
        draw.polygon([(x + u * np.cos(turn) - v * np.sin(turn), y + u * np.sin(turn) + v * np.cos(turn)) for u, v in zip(px, py)], fill=(*green.astype(int).clip(0, 255), 255))
    image.resize((size, size), Image.LANCZOS).save(TEXTURES / f"{name}.png")
    return name


def drawn():
    # Colours and bond compared with photographs taken in 2023-2026: warm grey slabs, dark cobbles.
    slabs = [(127, 119, 114), (121, 116, 113), (133, 124, 118), (115, 111, 109), (131, 117, 111)]
    stones("plaza", 7, 4, slabs, [0.3, 0.25, 0.18, 0.17, 0.10], 2, 0.5, 11, vary=0.045, mortar=(92, 86, 80))
    stones("road", 20, 12, [(92, 88, 88), (82, 80, 82), (106, 92, 88), (72, 70, 72)], [0.36, 0.3, 0.12, 0.22], 5, 0.5, 12, mortar=(56, 52, 50))
    stones("flags", 9, 5, [(127, 123, 114), (121, 120, 115), (133, 126, 114), (116, 116, 114), (124, 117, 109)], [0.3, 0.25, 0.2, 0.15, 0.1], 2.5, 0.37, 14, vary=0.05, mortar=(88, 84, 76))
    cobbles()
    andesite()
    shops()
    masonry("rubble", 7, [(142, 126, 108), (128, 114, 100), (150, 134, 112), (118, 108, 100), (138, 112, 94)], 0.12, 47, size=512, mortar=(122, 110, 94), swell=7)
    masonry("broken", 8, [(138, 131, 123), (128, 122, 116), (146, 138, 128), (133, 124, 117)], 0.07, 49, size=768, squash=1.0, mortar=(84, 78, 72), swell=2, settle=1)
    masonry("poly", 5, [(134, 116, 102), (124, 110, 102), (142, 122, 104), (118, 106, 98)], 0.035, 48, squash=1.3, mortar=(60, 52, 46))
    ashlar()
    roof_tiles()
    stones("zebra", 4, 2, [(176, 175, 170), (166, 165, 160)], [0.6, 0.4], 9, 0.5, 13, size=256, mortar=(74, 70, 68))
    random = np.random.default_rng(5)
    # Even ashlar, 36 cm courses, colours sampled from photographs of the Compañía.
    stones("pink", 10, 6, [(175, 140, 124), (168, 134, 118), (180, 146, 130), (161, 126, 111), (149, 118, 105)], [0.36, 0.28, 0.2, 0.11, 0.05], 1.3, 0.5, 21, vary=0.04)
    size = 1024  # carved stone: weathered, without joints
    broad, middle, fine = speckle(random, size, 30), speckle(random, size, 7), random.normal(size=(size, size))
    streak = speckle(random, size, 12) * np.clip(broad, 0, 2)
    colour = np.array([172.0, 137, 120]) * (1 + 0.045 * broad + 0.03 * middle + 0.03 * fine - 0.03 * np.abs(streak))[..., None]
    save_drawn("pinksmooth", colour, middle * 0.5 + fine * 0.12, 0.35)
    noise = speckle(random, 256, 5)
    save_drawn("metal", np.full((256, 256, 3), 235.0) * (1 + 0.02 * noise)[..., None], noise, 0.15)
    grain = speckle(random, 512, 1.2) * 0.5 + speckle(random, 512, 4) * 0.6 + speckle(random, 512, 14) * 0.4  # over the scanned walls
    grain = 131 + 17 * np.clip(grain, -2.6, 2.6)
    Image.fromarray(np.dstack([grain, np.full_like(grain, 128), np.full_like(grain, 128)]).astype(np.uint8)).save(OUT / "grain.webp", quality=80)
    leaves()
    leaves("petals", 256, (205, 205, 205), 300)
    clods = speckle(random, 512, 4) * 0.6 + speckle(random, 512, 1.5) * 0.4
    save_drawn("soil", np.array([88.0, 66, 50]) * (1 + 0.14 * clods + 0.04 * random.normal(size=(512, 512)))[..., None], clods, 1.2)
    waves = speckle(random, 512, 14) + 0.6 * speckle(random, 512, 7)
    save_drawn("water", np.array([104.0, 136, 124]) * (1 + 0.06 * waves)[..., None], waves, 2.2)
    strands = np.clip(0.55 + 0.35 * np.cumsum(random.normal(size=(256, 64)), 0) / 9 + 0.3 * random.normal(size=(256, 64)), 0, 1)
    across = 1 - np.abs(np.linspace(-1, 1, 64)) ** 1.5
    jet = np.dstack([np.full((256, 64, 3), 238), strands * across * 190]).astype(np.uint8)
    Image.fromarray(jet, "RGBA").save(TEXTURES / "jet.png")
    return "drawn: plaza, road, metal, leaves"


def sky():
    files = json.loads(get(f"https://api.polyhaven.com/files/{SKY}"))
    (OUT / "sky.hdr").write_bytes(get(files["hdri"]["1k"]["hdr"]["url"]))
    image = Image.open(io.BytesIO(get(files["tonemapped"]["url"]))).convert("RGB").resize((4096, 2048), Image.LANCZOS)
    image.save(OUT / "sky.webp", quality=84)
    small = np.asarray(image.resize((512, 256)), float).sum(2)
    row, column = np.unravel_index(small.argmax(), small.shape)
    return f"sky, sun at {column / 512:.3f} of the width, {90 - row / 256 * 180:.0f} degrees up"


if __name__ == "__main__":
    TEXTURES.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = None
    with ThreadPoolExecutor(7) as pool:
        jobs = [pool.submit(sky), pool.submit(drawn)] + [pool.submit(material, m) for m in MATERIALS.items()]
        for job in jobs:
            print(job.result())
