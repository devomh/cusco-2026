"""The Cathedral's two towers, drawn afresh: shafts with clock and windows, belfries with their bells, domes and pinnacles.

Plans, depths and heights are read off the drone scan (piers and openings to about 5 cm), mouldings and blockwork off
"Cusco. Peru - Laslovarga (14).jpg", straightened and laid over it; the tops also from "Cuzco - panoramio - Elvis
Boaventura.jpg" and "Catedral, en Plaza de Armas del Cuzco - panoramio (2).jpg". Guessed: that the inner and rear sides of a belfry
are like the outer ones, its inside, and that no bells hang there.

A belfry is drawn about its own middle, front towards -d, and turned to its four sides. The shafts are drawn on the
left and mirrored like the rest of the front (see cathedral.py).
"""
import numpy as np
import trimesh
from PIL import Image
from shapely import unary_union
from shapely.geometry import Point, Polygon, box

import cathedral
from arcade import SCALE, SURFACES, WOOD, linear
from cathedral import AXIS, BACK, FLOOR, GREY, LEFT, RIGHT, SALMON, SINK, SOOT, Front, Scan, bow, letters_of, mirror, pinnacle, moved, settle, spike, stained, thick, tint, unit, warmer

FRONT = -0.57  # the shafts stand this much before the front between them
OUTER = 0.93  # outer wall of the left shaft
P, W, IN = 4.2, 3.85, 2.85  # from the middle of a belfry to its piers, its walls and their inner side
# Middle (t, d), depth against width, and how much lower than the left one: (at the foot, more per metre of height).
BELFRIES = ((5.07, 3.57, 0.985, 0.0, 0.0), (42.02, 3.46, 0.967, 0.3, 0.0125))
FOOT, TOP = 20.3, 29.95
ARCH, HALF, SILL, SPRING = 1.45, 0.78, 22.0, 25.4  # the openings


# -- shafts ----------------------------------------------------------------------------------------------------------
def shaft(m, look, side, flip):
    """Plain walls of squared stone on a moulded foot, under the great cornice."""
    window = box(4.68, 12.7, 5.75, 14.05) if not flip else box(4.7, 12.72, 5.8, 14.2)
    holes = [box(t - 0.09, 18.24, t + 0.09, 18.47) for t in ((1.8, 3.6, 7.44, 9.25) if not flip else (2.12, 4.4, 6.52, 8.83))]
    if not flip:
        holes += [box(t - 0.055, 15.74, t + 0.055, 16.03) for t in (4.12, 4.68, 5.7, 6.3)]  # below the clock
    openings = unary_union([window, *holes])
    m.ashlar(box(OUTER, 4.8, LEFT, 18.55).difference(openings), FRONT, look, 0.36, (0.3, 0.62))
    m.tone(SALMON)
    m.slab("andesite", window.buffer(0.1, join_style="mitre").difference(window), FRONT + 0.03, FRONT + (0.34 if not flip else 0.9), back=False)
    m.tone((40, 37, 35))
    for hole in holes:
        m.slab("andesite", hole.buffer(0.03), FRONT + 0.2, FRONT + 0.22, back=False)
        m.slab("andesite", hole.buffer(0.03, join_style="mitre").difference(hole), FRONT + 0.03, FRONT + 0.2, back=False)
    # Panes: set in a frame on the left, deep in the dark on the right.
    d = FRONT + (0.26 if not flip else 0.85)
    m.slab("glass", window, d, d + 0.02, back=False)
    if not flip:
        m.tint = {"wood": tint((92, 72, 58), WOOD)}
        m.slab("wood", window.difference(window.buffer(-0.06, join_style="mitre")), d - 0.05, d, back=False)
    # Outer wall with small arched windows; its rear corner steps back where the side wall of the nave ends.
    arched = lambda a, b, u0, u1: Polygon([(a, u0), (b, u0), *bow((a + b) / 2, u1 - (b - a) / 2, (b - a) / 2, (b - a) / 2, 0, 180, 17)])
    lights = [(3.1, 3.68, 16.94, 17.98), (4.53, 5.66, 11.8, 13.4), (4.7, 5.5, 8.5, 9.63)] if not flip else [(4.53, 5.47, 11.42, 13.0), (4.68, 5.33, 8.42, 9.28)]
    vents = [(d, 18.67) for d in ((0.72, 2.64, 4.45, 6.39) if not flip else (0.33, 2.5, 4.64, 6.8))]
    for low, high, far in ((4.8, 14.6, 8.25), (14.6, 18.55, 7.85)):
        part = Front()
        part.random = m.random
        windows = [arched(far - b, far - a, u0, u1) for a, b, u0, u1 in lights if low < u0 < high]
        gaps = [box(far - d - 0.09, u - 0.36, far - d + 0.09, u - 0.14) for d, u in vents if low < u - 0.3 < high]
        part.ashlar(box(0, low, far - FRONT, high).difference(unary_union([*windows, *gaps])), 0, lambda x, u, w, h, far=far: side(far - x, u, w, h), 0.36, (0.3, 0.62))
        for shape in windows:
            part.tone(SALMON)
            part.slab("andesite", shape.buffer(0.08).difference(shape), 0.03, 0.75, back=False)
            part.slab("glass", shape, 0.62, 0.64, back=False)
            part.tint = {"metal": linear(44, 42, 40) / linear(235, 235, 235)}
            t0, u0, t1, u1 = shape.bounds
            bars = [box(x - 0.012, u0, x + 0.012, u1) for x in np.arange(t0 + 0.14, t1 - 0.05, 0.16)] + [box(t0, y - 0.012, t1, y + 0.012) for y in np.arange(u0 + 0.2, u1 - 0.05, 0.3)]
            part.slab("metal", unary_union(bars).intersection(shape), 0.5, 0.52, back=False)
        part.tone((40, 37, 35))
        for shape in gaps:
            part.slab("andesite", shape.buffer(0.03), 0.2, 0.22, back=False)
            part.slab("andesite", shape.buffer(0.03, join_style="mitre").difference(shape), 0.03, 0.2, back=False)
        m.onto(part, (OUTER, far), (OUTER, FRONT))
    line = [(OUTER, 8.25), (OUTER, FRONT), (LEFT, FRONT), (LEFT, 0.1)]
    m.coursed(line[2:], 4.4, 18.55, lambda t, u, w, h: look(t - 0.4, u, w, h), 0.36, (0.3, 0.6))
    m.tone((146, 126, 111))
    m.ledge(line, [(0.25, FLOOR), (0.25, 4.36), (0.22, 4.4), (0.2, 4.44), (0.21, 4.52), (0.15, 4.6), (0.09, 4.64), (0.1, 4.71), (0.05, 4.78), (0, 4.84)], top=False)
    # The cornice runs round the back as well, above the roofs.
    crowned = [(8.3, 7.85), (OUTER, 7.85), (OUTER, FRONT), (LEFT, FRONT), (LEFT, 0.1)]
    set_out = [(8.3, 7.89), (OUTER - 0.04, 7.89), (OUTER - 0.04, FRONT - 0.04), (LEFT + 0.04, FRONT - 0.04), (LEFT + 0.04, 0.1)]
    m.coursed(set_out, 18.7, 19.62, look, 0.3, (0.5, 0.9))
    cathedral.crown(m, crowned)
    m.tone(SOOT)
    m.plate([(8.3, 7.95), (OUTER - 0.1, 7.95), (OUTER - 0.1, FRONT - 0.1), (LEFT + 0.1, FRONT - 0.1), (LEFT + 0.1, BACK), (8.3, BACK)], 20.49)


def clock(m, t=5.17, u=17.1, r=0.89, d=FRONT):
    """White dial with Roman numerals."""
    disc = Point(t, u)
    m.tone((70, 68, 66))
    m.slab("andesite", disc.buffer(r + 0.04, 16).difference(disc.buffer(r - 0.03, 16)), d - 0.17, d, back=False)
    white = {"metal": np.clip(linear(214, 214, 208) / linear(235, 235, 235) / cathedral.LIGHT, 0, 1)}
    black = {"metal": linear(38, 38, 42) / linear(235, 235, 235)}
    m.tint = white
    m.slab("metal", disc.buffer(r - 0.02, 16), d - 0.13, d, back=False)
    m.tint = black
    marks = [disc.buffer(q + 0.008, 16).difference(disc.buffer(q - 0.008, 16)) for q in (r - 0.07, r - 0.13, r - 0.38)]
    for k in range(60):
        w = k * np.pi / 30
        way = np.array([np.sin(w), np.cos(w)])
        marks.append(thick([way * (r - 0.13) + (t, u), way * (r - 0.07) + (t, u)], 0.03 if k % 5 == 0 else 0.012))
    for k, word in enumerate(("XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI")):
        w = k * np.pi / 6
        up, across = np.array([np.sin(w), np.cos(w)]), np.array([np.cos(w), -np.sin(w)])
        wide = {"I": 0.05, "V": 0.1, "X": 0.11}
        x = -sum(wide[c] for c in word) / 2
        for c in word:
            x += wide[c] / 2
            for stroke in cathedral.GLYPHS[c]:
                marks.append(thick([np.array([t, u]) + up * (r - 0.255 + 0.095 * b) + across * (x + a * wide[c] * 0.36) for a, b in stroke], 0.024))
            x += wide[c] / 2
    for w, long, w0 in ((np.radians(-35), 0.4, 0.05), (np.radians(92), 0.62, 0.035)):  # ten to three-ish, as in the scan
        way = np.array([np.sin(w), np.cos(w)])
        marks.append(thick([np.array([t, u]) - way * 0.12, np.array([t, u]) + way * long], w0))
    m.slab("metal", unary_union([*marks, disc.buffer(0.045)]), d - 0.137, d - 0.13, back=False)


def signs(m):
    """On the right shaft, not mirrored: name of the church, shield of protected monuments, blocked opening."""
    lift = lambda t: 2 * SINK * (t - AXIS)  # what settle() takes away again
    u, d = 6.75 + lift(38.5), FRONT
    m.tint = {"metal": linear(58, 46, 38) / linear(235, 235, 235)}
    for word, x, y in (("BASILICA DE", 38.55, u + 0.09), ("LA CATEDRAL", 38.57, u - 0.09)):
        m.slab("metal", unary_union([thick([(x + a + p * 0.032, y + q * 0.055) for p, q in stroke], 0.017) for a, stroke in letters_of(word, 0.058)]), d - 0.025, d, back=False)
    c, blue, white = 37.72, linear(74, 112, 150), linear(222, 224, 224)
    shield = Polygon([(c - 0.17, u + 0.17), (c + 0.17, u + 0.17), (c + 0.17, u - 0.07), (c, u - 0.24), (c - 0.17, u - 0.07)])
    m.tint = {"metal": blue / linear(235, 235, 235)}
    m.slab("metal", shield, d - 0.02, d, back=False)
    m.tint = {"metal": white / linear(235, 235, 235)}
    m.slab("metal", unary_union([Polygon([(c - 0.17, u + 0.17), (c, u + 0.02), (c - 0.17, u - 0.07)]), Polygon([(c + 0.17, u + 0.17), (c, u + 0.02), (c + 0.17, u - 0.07)])]).intersection(shield.buffer(-0.012)), d - 0.024, d - 0.02, back=False)
    u = 6.3 + lift(41.7)
    m.tone((98, 98, 90))
    m.slab("andesite", box(41.42, u, 42.0, u + 0.76), d - 0.03, d, back=False)


# -- belfries --------------------------------------------------------------------------------------------------------
def turned_to(v, k):
    """Turn (t, u, d) about the middle, k quarter turns, so that the front comes to face the next side."""
    for _ in range(k % 4):
        v = np.column_stack([-v[:, 2], v[:, 1], v[:, 0]])
    return v


def quarter(line, k):
    v = turned_to(np.array([(t, 0, d) for t, d in line], float), k)
    return [(t, d) for t, _, d in v]


SIDE = [(-3.7, -3.7), (-3.7, -3.95), (-3.42, -3.95), (-3.42, -P), (-2.68, -P), (-2.68, -W), (-0.41, -W), (-0.41, -P), (0.41, -P), (0.41, -W), (2.68, -W), (2.68, -P), (3.42, -P), (3.42, -3.95), (3.7, -3.95)]
RING = [q for k in range(4) for q in quarter(SIDE, k)] + [(-3.7, -3.7)]
CORNER = [(2.68, -W), (2.68, -P), (3.42, -P), (3.42, -3.95), (3.7, -3.95), (3.7, -3.7), (3.95, -3.7), (3.95, -3.42), (P, -3.42), (P, -2.68), (W, -2.68)]
MIDDLE = [(-0.41, -W), (-0.41, -P), (0.41, -P), (0.41, -W)]


def belfry(m, look):
    """look(t, u, w, h) with t from the middle of the front."""
    dark, warm = (74, 64, 57), (158, 131, 115)
    # Foot.
    sides = [(quarter(RING[a : a + 2], 0), look) for a in range(len(RING) - 1)]
    for line, tone in sides:
        m.coursed(line, FOOT, 21.54, lambda t, u, w, h: tone(t * 0.95, max(u, 20.8), w, h), 0.36, (0.35, 0.7))
    m.tone(warm)
    m.ledge(RING, [(0, 21.5), (0.04, 21.53), (0.04, 21.58), (0.1, 21.65), (0.12, 21.7), (0.12, 21.8), (0.06, 21.86), (0.05, 21.93), (0, 21.96)])
    holes = []
    for c in (-ARCH, ARCH):
        holes.append(Polygon([(c - HALF, SILL), (c + HALF, SILL), *bow(c, SPRING, HALF, HALF, 0, 180, 23)]))
    opening = unary_union(holes)
    around_ = unary_union([Polygon([(c - HALF - 0.24, SILL), (c + HALF + 0.24, SILL), *bow(c, SPRING, HALF + 0.24, HALF + 0.24, 0, 180, 23)]) for c in (-ARCH, ARCH)])
    inner = unary_union([Polygon([(c - HALF - 0.12, SILL), (c + HALF + 0.12, SILL), *bow(c, SPRING, HALF + 0.12, HALF + 0.12, 0, 180, 23)]) for c in (-ARCH, ARCH)])
    for k in range(4):
        side = Front()
        side.random = m.random
        # In turn the front's own stones and their mirror image.
        seen = (lambda t, u, w, h: look(t, u, w, h)) if k % 2 == 0 else (lambda t, u, w, h: look(-t, u, w, h))
        side.tone((132, 110, 97))
        side.slab("andesite", box(-3.5, 21.9, 3.5, 28.0).difference(opening), -W + 0.02, -IN)
        for a, b in ((-2.68, -0.41), (0.41, 2.68)):
            side.ashlar(box(a, 21.95, b, 28.02).difference(around_), -W, seen, 0.33, (0.4, 0.8))
        side.tone(warm)
        side.slab("andesite", around_.difference(inner), -W - 0.045, -W + 0.03, back=False)
        side.slab("andesite", inner.difference(opening), -W - 0.02, -W + 0.03, back=False)
        for c in (-ARCH, ARCH):
            side.box("andesite", c - HALF, c + HALF, SILL - 0.1, SILL + 0.01, -W - 0.05, -IN)
            for s in (-1, 1):  # imposts, which run on along the reveal
                a, b = sorted((c + s * (HALF - 0.05), c + s * (HALF + 0.27)))
                side.box("andesite", a, b, SPRING - 0.02, SPRING + 0.07, -W - 0.11, -IN)
                a, b = sorted((c + s * (HALF - 0.02), c + s * (HALF + 0.25)))
                side.box("andesite", a, b, SPRING - 0.1, SPRING - 0.02, -W - 0.075, -IN)
        side.tint = {"wood": tint((104, 90, 76), WOOD)}
        for c in (-ARCH, ARCH):
            side.box("wood", c - HALF - 0.05, c + HALF + 0.05, 25.1, 25.29, -W + 0.36, -W + 0.56)
        # Piers of alternately whole and divided blocks.
        side.tone(dark)
        side.ledge(CORNER, [(0, 21.9), (0, 26.6)], top=False)
        side.ledge(MIDDLE, [(0, 21.9), (0, 26.6)], top=False)
        rows = np.linspace(22.03, 26.52, 17)
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            block = [(0, a + 0.012), (0.05, a + 0.04), (0.05, b - 0.04), (0, b - 0.012)]
            joint = 0.085
            if i % 2:
                corner = [CORNER]
                middle = [MIDDLE]
            else:
                x = 3.05
                corner = [[(2.68, -W), (2.68, -P), (x - joint, -P), (x - joint, -P + 0.03)], [(x + joint, -P + 0.03), (x + joint, -P), *CORNER[2:9], (P, -x - joint), (P - 0.03, -x - joint)], [(P - 0.03, -x + joint), (P, -x + joint), *CORNER[9:]]]
                middle = [[*MIDDLE[:2], (-joint, -P), (-joint, -P + 0.03)], [(joint, -P + 0.03), (joint, -P), *MIDDLE[2:]]]
            for lines, t in ((corner, 3.05), (middle, 0.0)):
                for line in lines:
                    keep = seen(t, (a + b) / 2, 0.5, 0.2)
                    side.tint = {"andesite": keep}
                    side.ledge(line, block, top=False, under=False)
        # Capitals.
        side.tone(warm)
        for line in (CORNER, MIDDLE):
            side.ledge(line, [(0, 26.52), (0.03, 26.55), (0.03, 26.61), (0, 26.64), (0, 26.72), (0.05, 26.76), (0.08, 26.83), (0.13, 26.87), (0.15, 26.9), (0.15, 26.98), (0.0, 27.02)], top=False)
        for material, q in side.parts.items():
            start = 0
            for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
                m.add(material, turned_to(v, k), turned_to(n, k), uv * SCALE[material], f - start, colour)
                start += len(v)
    # Entablature all round.
    for line, tone in sides:
        a, b = line
        if abs(a[0]) < W - 0.01 and abs(b[0]) < W - 0.01 and abs(a[1]) == W and abs(b[1]) == W or abs(a[1]) < W - 0.01 and abs(b[1]) < W - 0.01 and abs(a[0]) == W and abs(b[0]) == W:
            continue  # the walls are up already
        m.coursed(line, 27.0, 28.02, lambda t, u, w, h: tone(t, u, w, h), 0.34, (0.4, 0.8))
    m.tone(warm)
    m.ledge(RING, [(0, 26.86), (0.035, 26.88), (0.035, 26.93), (0, 26.95)], top=False, under=False)
    m.ledge(RING, [(0, 27.28), (0.03, 27.3), (0.05, 27.34), (0.05, 27.38), (0, 27.4)], top=False, under=False)
    m.ledge(RING, [(0, 27.82), (0.05, 27.85), (0.05, 27.92), (0.1, 27.95), (0.13, 28.0), (0.22, 28.05), (0.3, 28.08), (0.36, 28.1)], top=False, under=False)
    m.tone((138, 124, 111))
    m.ledge(RING, [(0.36, 28.1), (0.375, 28.12), (0.375, 28.36)], top=False, under=False)
    stained(m, moved(RING, 0.395), 28.11, 28.37)
    m.tone(SOOT)
    m.ledge(RING, [(0.39, 28.36), (0.43, 28.38), (0.44, 28.43), (0.48, 28.46), (0.49, 28.54), (0.46, 28.62), (0.38, 28.68), (0.0, 28.73)], under=False)
    # Parapet.
    for line, tone in sides:
        m.coursed(line, 28.7, 29.6, lambda t, u, w, h: tone(t, min(u, 29.35), w, h), 0.3, (0.35, 0.65))
    m.tone(GREY)
    m.ledge(RING, [(0, 29.54), (0.04, 29.56), (0.04, 29.62)], top=False, under=False)
    m.tone((84, 80, 76))
    m.ledge(RING, [(0.04, 29.62), (0.1, 29.65), (0.14, 29.72), (0.15, 29.8), (0.12, 29.88), (0.04, 29.94), (0, TOP)], under=False)
    # Inside: floor and ceiling.
    m.tone((82, 72, 64))
    m.plate(cathedral.post(0, 0, 3.2), 21.97)
    m.plate(cathedral.post(0, 0, 3.2), 26.5, up=-1)


def bell(m, c, u, r, h, rgb):
    """Hung by its crown and ropes from the beam; r = radius at the lip, u = its height."""
    d = -W + 0.46
    m.tint = {"metal": linear(*rgb) / linear(235, 235, 235)}
    m.turned("metal", c, d, [(r * p, u + h * q) for p, q in ((0.86, 0.02), (0.97, 0.0), (1.0, 0.02), (0.97, 0.07), (0.84, 0.16), (0.72, 0.3), (0.65, 0.48), (0.61, 0.66), (0.585, 0.82), (0.54, 0.91), (0.42, 0.97), (0.0, 1.0))], 28)
    for q in (0.12, 0.74, 0.8):  # raised rings
        p = np.interp(q, (0.07, 0.16, 0.3, 0.48, 0.66, 0.82), (0.97, 0.84, 0.72, 0.65, 0.61, 0.585))
        m.turned("metal", c, d, [(r * p, u + h * (q - 0.012)), (r * p + 0.012, u + h * q), (r * p, u + h * (q + 0.012))], 28)
    for w in range(4):  # loops of the crown
        x, z = 0.1 * np.cos(w * np.pi / 2), 0.1 * np.sin(w * np.pi / 2)
        m.turned("metal", c + x, d + z, [(0.03, u + h * 0.97), (0.035, u + h + 0.08), (0.02, u + h + 0.13)], 7)
    m.tint = {"wood": tint((74, 62, 52), WOOD)}
    m.box("wood", c - 0.11, c + 0.11, u + h + 0.06, 25.33, d - 0.13, d + 0.13)  # ropes round the beam
    m.tint = {"metal": linear(30, 28, 27) / linear(235, 235, 235)}
    m.plate(np.array([(c + r * 0.87 * np.cos(w), d + r * 0.87 * np.sin(w)) for w in np.linspace(0, 2 * np.pi, 25)[:-1]]), u + h * 0.03, "metal", -1)
    m.tint = {"metal": linear(112, 96, 78) / linear(235, 235, 235)}
    m.turned("metal", c, d, [(0.045, u - 0.12), (0.06, u - 0.06), (0.03, u + 0.02)], 8)
    m.turned("metal", c, d, [(0.016, 21.97), (0.016, u - 0.1)], 6)  # its rope


def tower_top(m):
    """Above the parapet: eight big pinnacles with spikes between them, a striped dome and its tiered lantern."""
    t, d, u = 0.0, 0.0, TOP
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            if x or y:
                far = 3.4 if x and y else 3.78
                pinnacle(m, x * far, u, y * far, 0 if x and y else 1, 1.06 if x and y else 1.12)
    for k in range(4):
        for s in (-1, 1):
            for along, size in ((0.95, 0.65), (1.55, 1.05), (2.15, 0.65)):
                [(x, z)] = quarter([(along * s, -W + 0.05)], k)
                spike(m, x, u, z, size)
    # Low drum, dome and ribs.
    r, foot, high = 2.93, u + 0.32, 3.4
    m.tone(GREY)
    m.turned("andesite", t, d, [(r + 0.05, u), (r + 0.05, foot - 0.12), (r + 0.16, foot - 0.08), (r + 0.19, foot), (r + 0.14, foot + 0.07), (r, foot + 0.1)], 48)
    a = np.linspace(0, np.pi / 2 * 0.86, 13)
    m.tone((164, 153, 137))
    m.turned("andesite", t, d, np.column_stack([r * np.cos(a), foot + high * np.sin(a)]), 64)
    m.tone((112, 102, 94))
    for k in range(16):
        w = 2 * np.pi * (k + 0.5) / 16
        side, way = np.array([-np.sin(w), np.cos(w)]), np.array([np.cos(w), np.sin(w)])
        for p, q in zip(a, a[1:]):
            strip = []
            for e in (p, q):
                wide, x, y = 0.17 * (0.45 + 0.55 * np.cos(e)), r * np.cos(e), foot + high * np.sin(e)
                n = unit(np.array([high * np.cos(e), r * np.sin(e)]))
                strip.append([np.array([t + (x + n[0] * o) * way[0] + side[0] * z, y + n[1] * o, d + (x + n[0] * o) * way[1] + side[1] * z]) for z, o in ((-wide, 0), (-wide, 0.07), (wide, 0.07), (wide, 0))])
            face = np.array([n[0] * way[0], n[1], n[0] * way[1]])
            for j, normal in ((0, -np.array([side[0], 0, side[1]])), (1, face), (2, np.array([side[0], 0, side[1]]))):
                m.quad("andesite", [strip[0][j], strip[0][j + 1], strip[1][j + 1], strip[1][j]], normal, [[0, 0], [0.3, 0], [0.3, 0.3], [0, 0.3]])
    # Lantern.
    b = foot + high * np.sin(a[-1]) - 0.1
    m.tone((118, 107, 98))
    m.turned("andesite", t, d, [(0.75, b), (1.0, b + 0.04), (1.02, b + 0.14), (0.9, b + 0.2), (0.62, b + 0.22), (0.56, b + 0.5), (0.64, b + 0.55), (0.66, b + 0.62), (0.56, b + 0.67), (0.47, b + 0.7), (0.44, b + 1.0), (0.53, b + 1.05), (0.54, b + 1.12), (0.42, b + 1.17), (0.33, b + 1.2), (0.28, b + 1.42), (0.35, b + 1.46), (0.34, b + 1.52), (0.18, b + 1.58), (0.13, b + 1.74), (0.1, b + 1.8)], 20)
    for k in range(8):
        w = np.pi / 4 * (k + 0.5)
        spike(m, t + 0.86 * np.cos(w), b + 0.18, d + 0.86 * np.sin(w), 1.25 if k % 2 else 0.8)
    m.tint = {"metal": linear(38, 38, 40) / linear(235, 235, 235)}  # iron cross over a ring
    m.turned("metal", t, d, [(0.025, b + 1.78), (0.022, b + 3.0)], 6)
    m.box("metal", t - 0.32, t + 0.32, b + 2.66, b + 2.71, d - 0.02, d + 0.02)
    m.rib(bow(t, b + 2.0, 0.17, 0.17, 0, 360, 19)[:-1], [(-0.018, d + 0.02), (-0.018, d - 0.02), (0.018, d - 0.02), (0.018, d + 0.02)], "metal", closed=True)


# -- all of it -------------------------------------------------------------------------------------------------------
def draw():
    """[(the parts of one tower, its middle)] in the coordinates of the front."""
    scan, out = Scan(), []
    for flip, (t0, d0, deep, low, lean) in enumerate(BELFRIES):
        m = Front()
        base = Front()
        base.random = np.random.default_rng(31 + flip)
        look = (lambda t, u, w, h: scan.look(2 * AXIS - t, u - SINK * 2 * (AXIS - t), w, h)) if flip else scan.look
        side = Scan("right" if flip else "left").look
        shaft(base, warmer(look, 0.25), warmer(lambda d, u, w, h: side(d, u - 0.4, w, h) if flip else side(d, u, w, h), 0.25), flip)
        mirror(m, base, flip)
        extra = Front()
        extra.random = np.random.default_rng(33)
        signs(extra) if flip else clock(extra)
        mirror(m, extra, False)
        for q in m.parts.values():
            q["v"] = [settle(v) for v in q["v"]]
        drop = lambda u: low + lean * (u - FOOT)
        above = Front()
        above.random = np.random.default_rng(41 + flip)
        belfry(above, warmer(lambda t, u, w, h: scan.look(t0 + t, u - drop(u), w, h), 0.2))
        for bell_ in ((-1.44, 24.03, 0.5, 0.95, (112, 122, 118)), (1.46, 24.03, 0.5, 0.95, (160, 158, 142))) if not flip else ((-1.6, 24.25, 0.52, 0.86, (134, 104, 92)), (1.32, 24.3, 0.46, 0.84, (122, 128, 124))):
            bell(above, *bell_)
        tower_top(above)
        for q in above.parts.values():
            q["v"] = [np.column_stack([v[:, 0] + t0, v[:, 1] - drop(v[:, 1]), v[:, 2] * deep + d0]) for v in q["v"]]
        mirror(m, above, False)
        out.append((m, (t0, d0)))
    return out


def shade(m, centre, beside=()):
    """Daylight from all four sides."""
    merged = cathedral.together(m)
    local = lambda v, k: turned_to(v - np.array([centre[0], 0, centre[1]]), -k)
    views = [cathedral.depths([(local(q[0], k), q[1]) for q in merged.values()] + [(local(v, k), f) for v, f in beside], -6.5, 3.0, 13.0, 33.0, 9.0) for k in range(4)]
    for name, q in merged.items():
        if name == "glass":
            continue
        v, f, n, uv, c = cathedral.fine(name, *q)
        light, total = np.zeros(len(v)), np.full(len(v), 1e-9)
        for k, depth in enumerate(views):
            p, z = local(v, k), turned_to(n, -k)[:, 2]
            weight = np.maximum(-z, 0) ** 2 + 0.3 * np.clip(-p[:, 2] / 4, 0, 1.2) ** 4 + 1e-6
            some = weight > 0.02
            light[some] += weight[some] * cathedral.daylight(p[some], turned_to(n, -k)[some], depth, -6.5, 3.0)
            total[some] += weight[some]
        cathedral.weather(m, name, v, f, n, uv, c, light / total)


def build(textures):
    """The finished meshes of the front and both towers."""
    SURFACES["andesite"] = trimesh.visual.material.PBRMaterial(
        name="andesite", metallicFactor=0.0, roughnessFactor=0.9, baseColorTexture=Image.open(textures / "andesite.jpg"), normalTexture=Image.open(textures / "andesite_normal.jpg")
    )
    m, both = cathedral.draw(), draw()
    solids = lambda part: [q[:2] for q in cathedral.together(part).values()]
    front, towers = solids(m), [solids(part) for part, _ in both]
    cathedral.shade(m, [s for tower in towers for s in tower])
    for part, centre in both:
        shade(part, centre, front)
        mirror(m, part, False)
    meshes = m.meshes("front", cathedral.frame(), textures)
    pane = trimesh.visual.material.PBRMaterial(name="pane", baseColorFactor=[5, 7, 9, 255], metallicFactor=0.0, roughnessFactor=0.08)
    for mesh in meshes.values():
        if mesh.visual.material.name == "glass":
            mesh.visual.material = pane
    return meshes


def cut_out(v, faces, uv):
    """Take what is drawn here and in cathedral.py out of a piece of the scan, along straight edges. v = east, up, north."""
    place = cathedral.frame()
    flat = v[:, [0, 2]] - place.origin
    p = np.column_stack([flat @ place.along, v[:, 1], flat @ place.back])
    whole = np.column_stack([p, v, uv])[faces]
    left, right = OUTER - 1.5, 2 * AXIS - OUTER + 1.5
    # (from, to, front, back, below, above)
    pieces = [(LEFT, RIGHT, -4, BACK, 0, 20.6), (9.3, 37.8, -4, BACK, 20.5, 24.3), (14, 33, -4, BACK, 24.3, 40)]
    pieces += [(c - 1.5, c + 1.5, -4, 2.2, 14.6, 18.6) for c in (13.03, 2 * AXIS - 13.03)]  # the windows' deep recesses
    pieces += [(left, right, -4, 0.45, 0, 20.6)]
    for a, b in ((left, OUTER + 0.5), (right - 2, right)):  # outer walls
        pieces += [(a, b, -4, 8.1, 0, 14.5), (a, b, -4, 7.7, 14.5, 20.6)]
    pieces += [(left, 8.0, 7.3, 9.0, 18.4, 20.6), (39.2, right, 7.3, 9.0, 18.4, 20.6)]  # cornice at the back
    pieces += [(left, 9.32, -4, 7.8, 20.0, 21.7), (37.75, right, -4, 7.6, 20.0, 21.7), (left, 10.3, -4, 8.9, 21.7, 40), (36.9, right, -4, 8.9, 21.7, 40)]
    pieces += [(left, 7.7, 7.3, 9.0, 20.5, 21.7), (39.5, right, 7.3, 9.0, 20.1, 21.7)]
    for a, b, near, far, low, top in pieces:
        tri, outside = whole, []
        for axis, limit, side in ((0, a, 1), (0, b, -1), (2, far, -1), (2, near, 1), (1, low, 1), (1, top, -1)):
            inner, outer = split(tri, axis, limit, side)
            outside.append(outer)
            tri = inner
        whole = np.concatenate(outside)
    done = whole.reshape(-1, whole.shape[-1])
    return done[:, 3:6], np.arange(len(done)).reshape(-1, 3), done[:, 6:]


def split(tri, axis, limit, side):
    """Cut triangles (n, 3, values) by a plane: what lies on the wanted side, and the rest."""
    h = (tri[:, :, axis] - limit) * side
    count = (h > 0).sum(1)
    inner, outer = [tri[count == 3]], [tri[count == 0]]
    for lone, keep in ((1, inner), (2, outer)):
        k = count == lone
        t, g = tri[k], h[k]
        first = np.argmax(g > 0, 1) if lone == 1 else np.argmax(g <= 0, 1)  # the corner that stands alone
        order = (first[:, None] + np.arange(3)) % 3
        t, g = np.take_along_axis(t, order[..., None], 1), np.take_along_axis(g, order, 1)
        ab = t[:, 0] + (t[:, 1] - t[:, 0]) * (g[:, 0] / (g[:, 0] - g[:, 1]))[:, None]
        ac = t[:, 0] + (t[:, 2] - t[:, 0]) * (g[:, 0] / (g[:, 0] - g[:, 2]))[:, None]
        keep.append(np.stack([t[:, 0], ab, ac], 1))
        other = outer if keep is inner else inner
        other += [np.stack([ab, t[:, 1], t[:, 2]], 1), np.stack([ab, t[:, 2], ac], 1)]
    return np.concatenate(inner), np.concatenate(outer)
