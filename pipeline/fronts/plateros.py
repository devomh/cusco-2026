"""Calle Plateros, and the two corners of the Plaza de Armas beside it: Calle del Medio 109 and El Mesón on Espaderos.

Positions were measured: each camera was found from mapped corners, then pixels were cast back onto the mapped walls.
On Plateros that is good to about 0.3 m near the camera and 1 m at the far end; heights to about 0.2 m. The houses further
up (from the three-storey one on) were seen from 100 m away: there it is about 2 m along the street and 0.4 m in height.
The three-storey house and the low one beside it got their heights from photographs taken close by, at night.

Heights called z are the model's own (metres above its zero), because floors run level while the streets fall. On two
walls the arcade block of the plaza takes up most of the length: there the whole side is made by the draw function.
"""
import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from arcade import arch, linear


PLAIN = {"plaster": (226, 220, 206), "wood": (170, 165, 160), "smooth": (138, 122, 111), "stone": (126, 112, 102), "metal": (235, 235, 235)}
WHITE, CREAM = (236, 235, 230), (236, 230, 210)
GREEN, BLUE, DEEP = (28, 86, 66), (44, 98, 178), (32, 56, 158)
WALNUT, HONEY = (62, 48, 40), (146, 92, 56)


# ---------------------------------------------------------------- shared pieces


def paint(m, **colours):
    """From now on these materials have these colours."""
    m.tint = {**m.tint, **{k: linear(*c) / linear(*PLAIN[k]) for k, c in colours.items()}}


def bow(c, half, spring, rise, base, n=6):
    """An arched opening with few corners, for things that are small or many."""
    a = np.linspace(0, np.pi, n + 1)
    return Polygon([(c + half, base), *np.column_stack([c + half * np.cos(a), spring + rise * np.sin(a)]), (c - half, base)])


def flower(m, c, u, w, h, d, petals=4):
    """A carved rosette lying on a panel at depth d."""
    a = np.arange(petals * 4) * np.pi / petals / 2
    r = np.tile([1.0, 0.86, 0.62, 0.86], petals)
    m.slab("wood", Polygon(np.column_stack([c + w * r * np.cos(a + np.pi / 4), u + h * r * np.sin(a + np.pi / 4)])), d - 0.03, d, back=False)


def jambs(m, f, tone, c, wide, tall, rise):
    """The sides of a doorway through a stone frame, where the plaster would show."""
    paint(m, smooth=tone)
    foot = max(f.street(c - wide / 2), f.street(c + wide / 2))
    way = arch(c, wide / 2, foot + tall - rise, rise, foot - 0.3) if rise else box(c - wide / 2, foot - 0.3, c + wide / 2, foot + tall)
    m.slab("smooth", way.difference(way.buffer(-0.012, join_style="mitre")), -0.06, 0.2, back=False)


def spindle(m, t, d, u0, u1, r=0.034, sides=4):
    h = u1 - u0
    m.turned("wood", t, d, [(r * 0.8, u0), (r * 1.25, u0 + h * 0.3), (r * 0.6, u0 + h * 0.62), (r, u0 + h * 0.8), (r * 0.8, u1)], sides)


def sash(m, c, half, u0, u1, d, columns=2, rows=3):
    """A glazed window standing at depth d."""
    m.box("glass", c - half, c + half, u0, u1, d + 0.04, d + 0.05, "lrbuk")
    for t in np.linspace(c - half, c + half, columns + 1):
        m.box("wood", t - 0.04, t + 0.04, u0, u1, d, d + 0.05, "kbu")
    for u in np.linspace(u0, u1, rows + 1):
        m.box("wood", c - half, c + half, u - 0.035, u + 0.035, d + 0.005, d + 0.05, "klr")


def balustrade(m, t0, t1, u0, u1, reach, colour, panels=4, board=0.4, gap=0.18, knobs=False):
    """A balcony with panelled boards below and turned bars above. u0: its underside, u1: top of the rail."""
    paint(m, wood=colour)
    m.box("wood", t0, t1, u0, u0 + 0.14, -reach, 0.0, "k")
    m.box("wood", t0 - 0.05, t1 + 0.05, u0 + 0.14, u0 + 0.21, -reach - 0.05, 0.0, "k")
    low, rail = u0 + 0.21 + board, u1 - 0.08
    m.box("wood", t0, t1, u0 + 0.21, low, -reach + 0.03, -reach + 0.06, "bu")
    for k in range(panels + 1):
        t = t0 + 0.045 + (t1 - t0 - 0.09) * k / panels
        m.box("wood", t - 0.045, t + 0.045, u0 + 0.21, low if 0 < k < panels else rail, -reach, -reach + 0.09, "bu")
        if k < panels:
            wide = (t1 - t0 - 0.09) / panels
            m.box("wood", t + 0.12, t + wide - 0.12, u0 + 0.3, low - 0.1, -reach + 0.01, -reach + 0.03, "k")
    m.box("wood", t0, t1, low - 0.03, low + 0.03, -reach - 0.01, -reach + 0.1)
    m.box("wood", t0 - 0.06, t1 + 0.06, rail, u1, -reach - 0.06, -reach + 0.12)
    for t in np.linspace(t0, t1, round((t1 - t0) / gap) + 1)[1:-1]:
        spindle(m, t, -reach + 0.045, low + 0.03, rail)
    for t in (t0, t1 - 0.09):  # the ends
        m.box("wood", t + 0.03, t + 0.06, u0 + 0.21, low, -reach + 0.09, 0.0, "fkbu")
        m.box("wood", t, t + 0.09, low - 0.03, low + 0.03, -reach + 0.1, 0.0, "fk")
        m.box("wood", t - 0.03, t + 0.12, rail, u1, -reach + 0.12, 0.0, "fk")
        for d in np.arange(-reach + gap + 0.04, -0.06, gap):
            spindle(m, t + 0.045, d, low + 0.03, rail)
        if knobs:
            m.turned("wood", t + 0.045, -reach + 0.045, [(0.03, u1), (0.075, u1 + 0.1), (0.075, u1 + 0.17), (0.02, u1 + 0.2)], 7)


def eave(m, t0, t1, wall, reach, drop, under, beams=None, hips=(False, False), inside=0.0, rise=None, gap=0.6):
    """The edge of a roof over a wall that ends at u = wall: its underside, a board along the edge, real tiles above.

    drop: how much lower the outer edge lies; inside: how far the tiles run on behind the face of the wall."""
    low = wall - drop
    paint(m, plaster=under)
    m.quad("plaster", [[t0, low, -reach], [t1, low, -reach], [t1, wall, 0], [t0, wall, 0]], [0, -1, 0], [[t0, 0], [t1, 0], [t1, reach], [t0, reach]])
    m.box("plaster", t0, t1, low, low + 0.12, -reach - 0.03, -reach, "k")
    for t, s in ((t0, -1), (t1, 1)):
        m.quad("plaster", [[t, low, -reach], [t, wall, 0], [t, wall + 0.3, 0], [t, low + 0.12, -reach]], [s, 0, 0], [[0, 0], [reach, 0], [reach, 0.3], [0, 0.1]])
    if beams:
        paint(m, wood=beams)
        for t in np.arange(t0 + 0.2, t1, gap):
            for x, s in ((t - 0.05, -1), (t + 0.05, 1)):
                m.quad("wood", [[x, low - 0.11, -reach], [x, wall - 0.11, 0], [x, wall, 0], [x, low, -reach]], [s, 0, 0], [[0, 0], [reach, 0], [reach, 0.1], [0, 0.1]])
            m.quad("wood", [[t - 0.05, low - 0.11, -reach], [t + 0.05, low - 0.11, -reach], [t + 0.05, wall - 0.11, 0], [t - 0.05, wall - 0.11, 0]], [0, -1, 0], [[0, 0], [0.1, 0], [0.1, reach], [0, reach]])
            m.box("wood", t - 0.05, t + 0.05, low - 0.11, low, -reach - 0.01, -reach, "k")
    m.tiles(t0, t1, low + 0.14, low + 0.14 + (rise or 0.36 * (reach + inside)), -reach - 0.06, inside, hips, 1.4)


def above(m, f, t0, t1, top, wall, holes=(), ends=(True, True), ridge=None, depth=5.0):
    """What a house has above the low roof city.py gives to the whole outline: wall, cheeks, and a roof.

    The roof runs up to the ridge of the low one, or to a ridge of its own and down again behind it."""
    low = f.top - 0.04
    if top < low + 0.08:
        return
    side = [(0, top + 0.2), (depth, ridge or f.top + 0.42 * depth)]
    if ridge:
        side.append((2 * depth, top + 0.2))
    paint(m, plaster=wall)
    m.slab("plaster", box(t0, low, t1, top).difference(unary_union(list(holes))), 0.0, 0.22, back=False)
    for t, s, wanted in ((t0, -1, ends[0]), (t1, 1, ends[1])):
        for (d0, u0), (d1, u1) in zip(side, side[1:]) if wanted else ():
            m.quad("plaster", [[t, low, d0], [t, low, d1], [t, u1, d1], [t, u0, d0]], [s, 0, 0], [[d0, low], [d1, low], [d1, u1], [d0, u0]])
    for (d0, u0), (d1, u1) in zip(side, side[1:]):
        m.quad("roof", [[t0, u0, d0], [t1, u0, d0], [t1, u1, d1], [t0, u1, d1]], [0, 1, -0.4 if u1 > u0 else 0.4], [[t0, d0], [t1, d0], [t1, d1], [t0, d1]], np.array([1.0, 0.84, 0.74]))
    if ridge:
        m.quad("plaster", [[t0, low, 2 * depth], [t1, low, 2 * depth], [t1, top + 0.2, 2 * depth], [t0, top + 0.2, 2 * depth]], [0, 0, 1], [[t0, 0], [t1, 0], [t1, 3], [t0, 3]])


def hole(c, wide, u0, u1):
    return box(c - wide / 2, u0, c + wide / 2, u1)


# ---------------------------------------------------------------- Calle del Medio 109: the side of the arcade house

# The plaza front is Portal de Comercio 5.01 of arcade.py; its string course and eave are carried on round the corner.
MEDIO = -0.29  # z of the street at the middle of this side
MEDIO_END = (-73.08, -80.02)  # 14.7 m from the corner: found by fitting a camera to the photo of both sides
STEP = 2.46
COLUMNS = [1.36 + STEP * k for k in range(6)]  # ends of the five arches
OUT = -0.3  # the side stands a little in front of the mapped line: behind the arches there is a shallow passage
STONE = (142, 122, 110)


def _carved_box(m, c, half, u0, u1, d):
    """The boxes of Calle del Medio: two rows of rosettes under a row of small arches."""
    reach = d - 0.36
    paint(m, wood=HONEY)
    m.box("wood", c - half - 0.05, c + half + 0.05, u0, u0 + 0.17, reach - 0.05, d, "k")
    m.box("wood", c - half - 0.03, c + half + 0.03, u1 - 0.05, u1, reach - 0.03, d, "k")
    for t in (c - half, c + half - 0.07):
        m.box("wood", t, t + 0.07, u0 + 0.17, u1 - 0.05, reach, d, "bu")
    paint(m, wood=(104, 62, 38))
    m.box("wood", c - half, c + half, u0 + 0.17, u1 - 0.05, reach + 0.05, reach + 0.07, "lrkbu")
    paint(m, wood=(158, 102, 62))
    rows = np.linspace(u0 + 0.17, u1 - 0.32, 3)
    for u in rows:
        m.box("wood", c - half, c + half, u, u + 0.045, reach + 0.01, reach + 0.05, "lrk")
    step = (2 * half - 0.1) / 3
    for k in range(3):
        t = c - half + 0.05 + (k + 0.5) * step
        if k:
            m.box("wood", t - step / 2 - 0.022, t - step / 2 + 0.022, u0 + 0.17, u1 - 0.3, reach + 0.01, reach + 0.05, "bu")
        for low, high in zip(rows, rows[1:]):
            flower(m, t, (low + high) / 2 + 0.02, step * 0.42, (high - low) * 0.44, reach + 0.05)
    small = (2 * half - 0.14) / 5
    row = box(c - half + 0.07, u1 - 0.28, c + half - 0.07, u1 - 0.05)
    m.slab("wood", row.difference(unary_union([bow(c - half + 0.07 + (k + 0.5) * small, small * 0.36, u1 - 0.17, 0.07, u1 - 0.29, 4) for k in range(5)])), reach + 0.01, reach + 0.05, back=False)


def _medio(m, f):
    length, string, top = f.length, 2.58 - MEDIO, 5.43 - MEDIO
    spring, foot = 1.14 - MEDIO, -0.9
    paint(m, stone=STONE, smooth=(150, 130, 117), plaster=(232, 229, 222))
    # Behind the arches: a white wall with the shop's windows, on the end wall of the arcade block.
    back = lambda t: 0.012 + 0.076 * t
    a, far = 3.24, back(length)
    m.quad("plaster", [[a, foot, back(a)], [length, foot, far], [length, string, far], [a, string, back(a)]], [0, 0, -1], [[0, 0], [length, 0], [length, 3], [0, 3]])
    m.quad("plaster", [[13.8, foot, 0], [13.8, string, 0], [13.68, string, far], [13.68, foot, far]], [-1, 0, 0], [[0, 0], [0, 3], [1, 3], [1, 0]])
    m.quad("plaster", [[0.5, string - 0.02, OUT], [length, string - 0.02, OUT], [length, string - 0.02, back(length)], [0.5, string - 0.02, 0.06]], [0, -1, 0], [[0, 0], [length, 0], [length, 1], [0, 1]])
    # f.street only knows the last metre of this side; the rest was read off the ground.
    street = lambda t: float(np.interp(t, (0, 3, 5, 8, 11, 14, 17), (-0.5, -0.4, -0.36, -0.28, -0.15, 0.08, 0.12))) - MEDIO
    paint(m, smooth=(112, 110, 110))  # paving: the mapped ground ends at the line of the houses
    for a, b in zip((3.3, 8, 11), (8, 11, length)):
        m.quad("smooth", [[a, street(a) + 0.03, OUT], [b, street(b) + 0.03, OUT], [b, street(b) + 0.03, back(b)], [a, street(a) + 0.03, back(a)]], [0, 1, 0], [[a, 0], [b, 0], [b, 1], [a, 1]])
    paint(m, smooth=(150, 130, 117))
    for c, half, low, high, kind in ((8.2, 0.75, 0.5, 1.6, 0), (12.45, 0.75, 0.5, 1.6, 2)):
        d, g = back(c - half) - 0.05, street(c)
        paint(m, wood=(214, 208, 198))
        ring = hole(c, 2 * half + 0.16, g + low - 0.08, g + high + 0.08).difference(hole(c, 2 * half, g + low, g + high))
        m.slab("wood", ring, d - 0.05, d, back=False)
        m.quad("shop", [[c - half, g + low, d], [c + half, g + low, d], [c + half, g + high, d], [c - half, g + high, d]], [0, 0, -1], [[(kind + a) / 4, b] for a, b in ((0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98))])
    # The stone arcade.
    wall = box(0, foot, length, string)
    half = STEP / 2 - 0.17
    for a, b in zip(COLUMNS, COLUMNS[1:]):
        c, rise = (a + b) / 2, 1.08
        opening = arch(c, half, spring, rise, foot - 1)
        wall = wall.difference(opening)
        m.slab("smooth", arch(c, half + 0.27, spring, rise + 0.22, spring).difference(arch(c, half, spring, rise, spring - 1)).intersection(box(a, spring, b, string)), OUT - 0.035, OUT, back=False)
    wall = wall.difference(box(COLUMNS[0] + 0.2, foot - 1, COLUMNS[-1] - 0.2, spring))
    m.slab("stone", wall, OUT, OUT + 0.42)
    for t in COLUMNS[1:-1]:
        g = street(t)
        m.box("smooth", t - 0.25, t + 0.25, g - 0.4, g + 0.18, OUT - 0.04, OUT + 0.44, "b")
        m.turned("smooth", t, OUT + 0.2, [(0.235, g + 0.18), (0.24, g + 0.26), (0.178, g + 0.31), (0.172, g + 0.7), (0.155, spring - 0.3), (0.185, spring - 0.26), (0.16, spring - 0.21), (0.22, spring - 0.1)], 12)
        m.box("smooth", t - 0.25, t + 0.25, spring - 0.1, spring + 0.01, OUT - 0.04, OUT + 0.45)
    for a, b in ((0, COLUMNS[0] + 0.2), (COLUMNS[-1] - 0.2, length)):  # mouldings of the two piers
        m.box("smooth", a - 0.04, b + 0.05, spring - 0.1, spring + 0.02, OUT - 0.05, OUT + 0.45, "k")
        m.box("smooth", a - 0.05, b + 0.06, foot, street((a + b) / 2) + 0.3, OUT - 0.07, OUT + 0.46, "k")
    m.box("smooth", -0.05, length, string - 0.13, string - 0.02, OUT - 0.1, 0.0, "k")
    m.box("smooth", -0.02, length, string - 0.02, string + 0.03, OUT - 0.05, 0.0, "k")
    # The cream floor above.
    tall, short = (2.2, 7.4, 12.3), (4.9, 9.87)
    holes = [hole(c, 1.12, string + 0.9, string + 2.32) for c in tall] + [hole(c, 1.05, string + 1.22, string + 2.3) for c in short]
    paint(m, plaster=(238, 217, 172))
    m.slab("plaster", box(0, string, length, top).difference(unary_union(holes)), OUT, OUT + 0.24)
    m.quad("plaster", [[length, string, OUT], [length, string, 1.3], [length, top, 1.3], [length, top, OUT]], [1, 0, 0], [[0, 0], [1.6, 0], [1.6, 3], [0, 3]])
    m.quad("plaster", [[0, string, OUT], [0, string, 0.12], [0, top, 0.12], [0, top, OUT]], [-1, 0, 0], [[0, 0], [0.4, 0], [0.4, 3], [0, 3]])
    paint(m, wood=(138, 86, 50))
    for c in tall:
        sash(m, c, 0.56, string + 0.9, string + 2.32, OUT + 0.14, 2, 3)
    for c in short:
        sash(m, c, 0.525, string + 1.22, string + 2.3, OUT + 0.14, 2, 3)
    for c in tall:
        _carved_box(m, c, 0.78, string + 0.24, string + 1.36, OUT)
    before = m.frame
    m.frame = type(before)(*before.at(0.0, OUT), np.arctan2(*before.along[::-1]))
    eave(m, -0.95, length, top, 0.95, 0.0, (238, 226, 192), hips=(True, False), inside=0.9, rise=0.75)
    m.frame = before


# ---------------------------------------------------------------- El Mesón: the side of Portal de Confituría 6.01

MESON = 0.95  # z of the street at the middle of this side


def _row(m, a, b, u0, u1, d, count, hanging=False):
    """Small arches on turned bars: over the panels, or (hanging) as a frieze with pendants."""
    step = (b - a) / count
    band = box(a, u1 - 0.15, b, u1).difference(unary_union([bow(a + (k + 0.5) * step, step * 0.38, u1 - 0.15, 0.1, u1 - 0.2, 4) for k in range(count)]))
    m.slab("wood", band, d, d + 0.04, back=False)
    for k in range(count + 1):
        if hanging:
            m.turned("wood", a + k * step, d + 0.02, [(0.01, u0), (0.035, u0 + 0.08), (0.02, u1 - 0.14)], 4)
        else:
            spindle(m, a + k * step, d + 0.02, u0, u1 - 0.13, 0.032, 4)


def _dark_balcony(m, a, b, u0, top, reach, bays, panels, arches):
    """Carved panels in two rows, small arches, a pane of glass, a frieze; closed at the ends."""
    paint(m, wood=WALNUT)
    face, sill, light = -reach, u0 + 1.36, top - 0.55
    m.box("wood", a, b, u0, u0 + 0.2, face - 0.05, 0.0, "k")
    m.box("wood", a, b, u0 + 0.2, u0 + 0.27, face - 0.1, 0.0, "k")
    for u, w in ((sill - 0.06, 0.05), (light, 0.03), (top - 0.12, 0.05), (u0 + 0.95, 0.02)):
        m.box("wood", a, b, u, u + 0.09, face - w, face + 0.06)
    posts = np.linspace(a + 0.06, b - 0.06, bays + 1)
    for t in posts:
        m.box("wood", t - 0.06, t + 0.06, u0 + 0.27, top, face - 0.02, face + 0.07, "bu")
    m.box("glass", a, b, sill, light, face + 0.05, face + 0.06, "lrbuk")
    paint(m, wood=(42, 32, 27))
    m.box("wood", a, b, u0 + 0.27, u0 + 0.97, face + 0.04, face + 0.06, "lrbuk")
    m.box("wood", a, b, u0 + 1.0, sill, face + 0.14, face + 0.15, "lrbuk")
    m.box("wood", a, b, light, top, face + 0.14, face + 0.15, "lrbuk")
    paint(m, wood=(80, 62, 52))
    for p, q in zip(posts, posts[1:]):
        p, q = p + 0.06, q - 0.06
        m.box("wood", p, q, u0 + 0.59, u0 + 0.64, face, face + 0.04, "lrk")
        wide = (q - p) / panels
        for k in range(panels):
            if k:
                m.box("wood", p + k * wide - 0.025, p + k * wide + 0.025, u0 + 0.27, u0 + 0.95, face, face + 0.04, "kbu")
            for u in (u0 + 0.43, u0 + 0.79):
                flower(m, p + (k + 0.5) * wide, u, wide * 0.44, 0.15, face + 0.04)
        _row(m, p, q, u0 + 1.03, sill - 0.05, face, arches)
        _row(m, p, q, light + 0.09, top - 0.11, face, arches, True)
    paint(m, wood=WALNUT)
    for t in (a, b - 0.05):
        m.box("wood", t, t + 0.05, u0 + 0.27, sill, face, 0.0, "k")
        m.box("glass", t + 0.02, t + 0.03, sill, light, face, 0.0, "fkbu")
        m.box("wood", t, t + 0.05, light, top, face, 0.0, "k")
        m.box("wood", t, t + 0.05, sill, light, face * 0.5 - 0.03, face * 0.5 + 0.03, "bu")


def _meson(m, f):
    length, string, top = f.length, 5.1 - MESON, 8.32 - MESON
    foot = -0.8
    way = arch(2.35, 1.2, 2.45, 1.05, foot - 1)
    shut, door, shop = hole(6.9, 1.45, 1.1, 3.35), hole(10.5, 1.6, 0.62, 3.1), hole(13.45, 1.35, foot, 2.95)
    stone = unary_union([box(0, foot, 5.0, string), box(0, foot, length, 0.62)]).difference(unary_union([way, shop]))
    paint(m, stone=(122, 106, 96), smooth=(112, 98, 90))
    m.slab("stone", stone, -0.05, 0.4)
    m.slab("smooth", arch(2.35, 1.5, 2.45, 1.35, 2.45).difference(arch(2.35, 1.2, 2.45, 1.05, 1)), -0.09, -0.05, back=False)
    for t in (1.0, 3.7):
        m.box("smooth", t - 0.28 if t < 2 else t - 0.17, t + 0.17 if t < 2 else t + 0.28, 2.3, 2.45, -0.12, 0.42, "k")
    m.box("smooth", 0, 5.0, string - 0.14, string, -0.13, 0.0, "k")
    paint(m, plaster=WHITE)
    m.slab("plaster", box(0, -0.2, length, top).difference(unary_union([stone, way, shut, door, shop])), 0.0, 0.24, back=False)
    # Shop window under a wooden grid, the folding doors with a barred light, the open shop.
    g = f.street(13.45)
    for c, half, u0, u1, kind in ((6.9, 0.725, 1.1, 2.75, 2), (13.45, 0.675, g, 2.5, 0)):
        m.quad("shop", [[c - half, u0, 0.16], [c + half, u0, 0.16], [c + half, u1, 0.16], [c - half, u1, 0.16]], [0, 0, -1], [[(kind + a) / 4, b] for a, b in ((0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98))])
    paint(m, wood=(108, 78, 54))
    for u in np.arange(2.78, 3.33, 0.07):
        m.box("wood", 6.2, 7.6, u, u + 0.04, 0.05, 0.08, "lrk")
    m.box("wood", 6.175, 7.625, 2.72, 3.35, 0.1, 0.12, "lrkbu")
    paint(m, wood=(74, 56, 44))
    m.box("wood", 12.775, 14.125, 2.5, 2.95, 0.1, 0.14, "lrku")
    m.box("wood", 9.7, 11.3, 0.62, 2.6, 0.12, 0.16, "lrkbu")
    for k in range(4):
        for u0, u1 in ((0.75, 1.5), (1.6, 2.5)):
            m.box("wood", 9.76 + k * 0.4, 10.04 + k * 0.4, u0, u1, 0.09, 0.12, "k")
    m.box("wood", 9.7, 11.3, 2.58, 2.66, 0.04, 0.16, "lrk")
    m.box("wood", 9.7, 11.3, 2.6, 3.1, 0.2, 0.22, "lrkbu")
    for t in np.linspace(9.8, 11.2, 9):
        spindle(m, t, 0.1, 2.66, 3.1, 0.03, 4)
    _dark_balcony(m, -0.85, 12.1, string + 0.03, top, 0.85, 7, 2, 5)
    _dark_balcony(m, 13.1, 15.6, string - 0.05, top - 0.02, 0.6, 1, 4, 8)
    eave(m, -1.3, length, top, 1.3, 0.0, (236, 234, 226), hips=(True, False), inside=0.6, rise=0.85)
    above(m, f, 11.0, length, top, WHITE, ends=(False, True))


# ---------------------------------------------------------------- Plateros 339: white, with blue boxes at the windows

AZUL = 2.93  # z of the street at the middle of the front
BOXES = ((2.6, 5.32, 6.39), (8.5, 5.55, 6.61), (12.3, 5.55, 6.61))  # middle, underside and rail in z


def _box_bay(m, c, half, u0, u1, reach):
    """One blue box: panels, a gap with turned bars, panels, a heavy rail."""
    paint(m, wood=BLUE)
    h, face = u1 - u0, -reach
    m.box("wood", c - half - 0.05, c + half + 0.05, u0, u0 + 0.16, face - 0.04, 0.0, "k")
    m.box("wood", c - half - 0.05, c + half + 0.05, u1 - 0.08, u1 - 0.04, face - 0.05, 0.0, "k")
    m.box("wood", c - half - 0.1, c + half + 0.1, u1 - 0.04, u1, face - 0.1, 0.0, "k")
    gap = (u0 + h * 0.4, u0 + h * 0.7)
    for low, high in ((u0 + 0.16, gap[0]), (gap[1], u1 - 0.08)):
        m.box("wood", c - half, c + half, low, high, face, face + 0.05, "lr")
        for s in (-1, 1):
            m.box("wood", c + s * half * 0.46 - half * 0.36, c + s * half * 0.46 + half * 0.36, low + 0.05, high - 0.04, face - 0.015, face, "k")
            m.box("wood", c + s * half - (0.05 if s > 0 else 0), c + s * half + (0 if s > 0 else 0.05), low, high, face, 0.0, "kfbu")
    for s in (-1, 1):
        m.box("wood", c + s * half - 0.05, c + s * half + 0.05, *gap, face - 0.005, face + 0.09, "bu")
        m.box("wood", c + s * (half - 0.025) - 0.025, c + s * (half - 0.025) + 0.025, *gap, face + 0.16, face + 0.2, "bu")
    for t in np.linspace(c - half, c + half, 9)[1:-1]:
        spindle(m, t, face + 0.045, *gap, 0.036)


def _blue_house(m, f):
    top, high = 8.2 - AZUL, 10.45 - AZUL
    above(m, f, 0.0, f.length, top, WHITE, UPSTAIRS)
    jambs(m, f, (150, 134, 122), 2.0, 1.3, 2.35, 0.65)
    for c, u0, u1 in BOXES:
        _box_bay(m, c, 0.64, u0 - AZUL, u1 - AZUL, 0.37)
    paint(m, wood=(206, 200, 188))
    m.box("wood", -0.0, f.length, top - 0.13, top - 0.05, -0.05, 0.0, "k")
    eave(m, 0.0, 4.6, top, 0.14, 0.03, (206, 200, 188), inside=0.2)
    eave(m, 4.6, f.length, top, 1.1, 0.14, (74, 58, 48), (60, 46, 40), inside=0.3)  # it stops short of the upper box
    # The storey that stands on the left part, with its own small box under the window.
    a, b, deep = 1.2, 7.1, 4.6
    window = hole(3.2, 0.95, 8.75 - AZUL, 9.95 - AZUL)
    paint(m, plaster=WHITE)
    m.slab("plaster", box(a, top, b, high).difference(window), -0.01, 0.2, back=False)
    paint(m, plaster=(128, 88, 72))
    for t, s in ((a, -1), (b, 1)):
        m.quad("plaster", [[t, top, 0], [t, top, deep], [t, high, deep], [t, high, 0]], [s, 0, 0], [[0, top], [deep, top], [deep, high], [0, high]])
        m.quad("plaster", [[t, high, 0], [t, high, deep], [t, high + 0.95, deep / 2], [t, high + 0.95, deep / 2]], [s, 0, 0], [[0, 0], [deep, 0], [2, 1], [2, 1]])
    m.quad("roof", [[a - 0.3, high + 0.95, deep / 2], [b + 0.2, high + 0.95, deep / 2], [b + 0.2, high, deep], [a - 0.3, high, deep]], [0, 1, 0.4], [[0, 0], [6, 0], [6, 2.4], [0, 2.4]], np.array([1.2, 0.98, 0.84]))
    paint(m, wood=BLUE)
    sash(m, 3.2, 0.475, 8.75 - AZUL, 9.95 - AZUL, 0.08, 2, 3)
    _box_bay(m, 3.2, 0.6, 7.82 - AZUL, 8.72 - AZUL, 0.4)
    eave(m, a - 0.5, b + 0.1, high, 1.0, 0.05, (232, 230, 224), inside=deep / 2, rise=1.0)


UPSTAIRS = [hole(2.6, 1.05, 2.6, 4.75), hole(8.5, 1.05, 2.7, 4.92), hole(12.3, 1.05, 2.7, 4.92), hole(15.0, 0.8, 3.55, 4.93)]


def _blue_front():
    tall = {"frame": None, "panes": (2, 4)}
    return {
        "name": "Plateros 339, blue boxes",
        "photos": ["Balcony - Calle Plateros 339 - Cusco - Peru - blue.jpg", "Calle Plateros - Cusco - Peru - view towards Plaza Haukaypata.jpg"],
        "line": ((-134.87, 1.83), (-146.2, 13.7)),
        "eaves": None,
        "wall": WHITE,
        "joinery": BLUE,
        "high": 0,
        "openings": [
            *(("window", (h.bounds[0] + h.bounds[2]) / 2, 1.05, h.bounds[1], h.bounds[3], BLUE, tall) for h in UPSTAIRS[:3]),
            ("shutter", 15.0, 0.8, 3.55, 4.93, BLUE, {"frame": None, "louvres": True}),
            ("shop", 2.0, 1.3, 0, 2.35, (60, 46, 40), {"arched": True, "wide": 0.16, "tone": (150, 134, 122), "inside": 1}),
            ("door", 9.1, 1.3, 0, 2.2, BLUE, {"frame": None}),
            ("shop", 13.75, 1.5, 0, 2.15, (60, 46, 40), {"frame": None, "inside": 0}),
        ],
        "bands": [(0, 16.4, -0.7, 0.95, 0.03, "plaster", (138, 129, 120)), (8.3, 9.9, 2.24, 2.5, 0.03, "smooth", (176, 160, 146))],
        "draw": _blue_house,
        "flat": [
            (0, 16.4, 4.1, 5.27, WHITE, 0.01), *((c - 0.7, c + 0.7, u0 - AZUL, u1 - AZUL, BLUE, 0.37) for c, u0, u1 in BOXES),
            *((h.bounds[0], h.bounds[2], h.bounds[1], h.bounds[3], (52, 82, 128), 0.03) for h in UPSTAIRS), (4.6, 16.4, 5.13, 5.4, (120, 78, 58), 1.1),
            (1.2, 7.1, 5.27, 7.5, WHITE, 0.02), (0.7, 7.2, 7.47, 7.75, (150, 98, 74), 1.0), (2.7, 3.7, 5.8, 7.0, (52, 82, 128), 0.05),
        ],
    }


# ---------------------------------------------------------------- Plateros 327: the long cream house with green balconies

VERDE = 2.42
DOORS = (1.6, 5.6, 10.5, 14.4, 18.9, 23.9, 27.7)


def _green_house(m, f):
    top = 8.05 - VERDE
    above(m, f, 0.0, f.length, top, CREAM, [hole(c, 1.25, 3.12, 5.02) for c in DOORS])
    for c in DOORS:
        balustrade(m, c - 1.2, min(c + 1.2, f.length - 0.05), 5.33 - VERDE, 6.44 - VERDE, 0.72, GREEN)
    paint(m, plaster=(226, 218, 198))
    for u0, u1, d in ((2.66, 2.78, 0.05), (2.78, 2.88, 0.09), (top - 0.34, top - 0.24, 0.06), (top - 0.24, top - 0.08, 0.14)):
        m.box("plaster", 0, f.length, u0, u1, -d, 0.0, "k")
    eave(m, 0.0, f.length, top, 1.15, 0.1, (238, 236, 230), inside=0.3)


def _green_front():
    plain = {"frame": "plaster", "tone": (240, 238, 230), "wide": 0.16}
    return {
        "name": "Plateros 327, green balconies",
        "photos": ["Balcony - Calle Plateros 327 - Cusco - Peru - green.jpg", "Calle Plateros - Cusco - Peru - view towards Plaza Haukaypata.jpg"],
        "line": ((-114.8, -19.2), (-134.87, 1.83)),
        "eaves": None,
        "wall": CREAM,
        "joinery": GREEN,
        "high": 0,
        "openings": [
            *(("window", c, 1.25, 3.12, 5.02, GREEN, {"frame": None, "panes": (4, 4)}) for c in DOORS),
            ("shop", 3.5, 1.7, 0, 2.3, (70, 54, 44), {**plain, "inside": 0}),
            ("door", 9.4, 1.3, 0, 2.25, (150, 140, 120), plain),
            ("door", 13.1, 1.3, 0, 2.2, (150, 140, 120), plain),
            ("shop", 17.9, 1.4, 0, 2.2, (70, 54, 44), {**plain, "inside": 3}),
            ("shop", 27.0, 1.6, 0, 2.1, (70, 54, 44), {**plain, "inside": 1}),
        ],
        "draw": _green_house,
        "flat": [(0, 29.1, 4.5, 5.63, CREAM, 0.01), (0, 29.1, 5.5, 5.8, (150, 98, 74), 1.15), *((c - 0.62, c + 0.62, 3.9, 5.02, (46, 74, 64), 0.03) for c in DOORS), *((c - 1.2, c + 1.2, 2.91, 4.02, GREEN, 0.72) for c in DOORS)],
    }


# ---------------------------------------------------------------- across the street, towards the plaza: whitewash and a deep blue balcony


def _whitewashed(m, f):
    a, b, u0, rail = 10.6, 13.5, 3.5, 5.02
    balustrade(m, a, b, u0, rail, 0.8, DEEP, panels=3, board=0.5, gap=0.17)
    for t in (a + 0.045, b - 0.045):  # slim posts carry a beam under the eave
        m.box("wood", t - 0.045, t + 0.045, rail, f.top - 0.36, -0.8, -0.71, "b")
        m.box("wood", t - 0.04, t + 0.04, f.top - 0.46, f.top - 0.36, -0.71, 0.0, "fk")
    m.box("wood", a, b, f.top - 0.5, f.top - 0.36, -0.8, -0.71)
    teeth = [(a + (b - a) * k / 24, u0 - 0.1 * (k % 2)) for k in range(25)]
    m.slab("wood", Polygon([(b, u0 + 0.02), (a, u0 + 0.02), *teeth]), -0.82, -0.8, back=False)
    for t in (a + 0.3, b + 0.02):  # louvred shutters folded back on the wall
        m.box("wood", t - 0.27, t + 0.27, 4.0, 6.35, -0.06, 0.0, "k")
        for u in np.arange(4.1, 6.25, 0.13):
            m.box("wood", t - 0.21, t + 0.21, u, u + 0.06, -0.075, -0.06, "k")
    # The narrow window has a rail of its own; carved flowers are picked out in white.
    m.box("wood", 3.58, 4.42, 5.0, 5.09, -0.14, 0.04)
    m.box("wood", 3.62, 4.38, 3.9, 3.99, -0.1, 0.04)
    for t in np.linspace(3.66, 4.34, 6):
        spindle(m, t, -0.06, 3.99, 5.0, 0.03)
    paint(m, wood=(228, 228, 226))
    for k in range(3):
        flower(m, a + (b - a) * (k + 0.5) / 3, u0 + 0.46, 0.19, 0.11, -0.8)
    for c in (3.86, 4.16):
        flower(m, c, 5.55, 0.07, 0.22, 0.07)
    for c in (11.82, 12.28):
        flower(m, c, 5.75, 0.08, 0.24, 0.07)
    jambs(m, f, (112, 98, 88), 9.75, 1.3, 2.7, 0.65)
    for s in (-1, 1):  # imposts and feet of the stone doorway
        t = 9.75 + s * 0.8
        g = f.street(9.75)
        m.box("smooth", t - 0.19, t + 0.19, g + 1.9, g + 2.06, -0.13, 0.0, "k")
        m.box("smooth", t - 0.18, t + 0.18, g - 0.3, g + 0.3, -0.11, 0.0, "k")


def _whitewashed_front():
    return {
        "name": "Plateros, whitewashed house with the deep blue balcony",
        "photos": ["Inca Road.jpg", "Calle Plateros - Cusco - Peru - view towards Plaza Haukaypata.jpg"],
        "line": ((-130.0, 9.8), (-118.5, -1.55)),
        "eave": 7.1,
        "wall": (226, 226, 224),
        "joinery": DEEP,
        "high": 0,
        "openings": [
            ("shutter", 4.0, 0.72, 3.95, 6.1, DEEP, {"frame": None}),
            ("shutter", 12.05, 1.0, 3.75, 6.3, DEEP, {"frame": None}),
            ("shop", 3.75, 1.45, 0, 2.35, (58, 48, 42), {"frame": None, "inside": 0}),
            ("door", 9.75, 1.3, 0, 2.7, (28, 44, 130), {"arched": True, "tone": (112, 98, 88), "wide": 0.3}),
            ("shop", 14.9, 1.4, 0, 2.3, DEEP, {"frame": None, "inside": 2}),
        ],
        "bands": [(0, 16.2, -0.7, 1.38, 0.02, "plaster", (112, 113, 118))],
        "draw": _whitewashed,
        "flat": [(10.6, 13.5, 3.45, 5.02, DEEP, 0.8), (3.58, 4.42, 3.9, 5.09, DEEP, 0.12)],
    }


# ---------------------------------------------------------------- Plateros 349: arches, and one turned balcony in the middle

UPPER, LOWER, MIDDLE = (2.5, 5.0, 7.7, 15.7, 18.65), (2.4, 4.7, 7.4, 11.5, 15.5, 18.55), 11.65
STUCCO, DARK = (178, 170, 154), (70, 52, 46)


def _arched_house(m, f):
    for c in LOWER:
        jambs(m, f, STUCCO, c, 1.2, 2.65, 0.6)
    for c in UPPER:  # a panel and turned bars stand inside each window
        paint(m, wood=DARK)
        m.box("wood", c - 0.5, c + 0.5, 3.22, 3.56, 0.03, 0.08, "lrkb")
        m.box("wood", c - 0.38, c + 0.38, 3.29, 3.5, 0.01, 0.03, "k")
        m.box("wood", c - 0.5, c + 0.5, 4.2, 4.28, 0.0, 0.08, "lrk")
        for t in np.linspace(c - 0.42, c + 0.42, 6):
            spindle(m, t, 0.045, 3.56, 4.2, 0.036)
    balustrade(m, MIDDLE - 1.35, MIDDLE + 1.35, 2.98, 4.18, 0.72, DARK, panels=3, board=0.36, gap=0.19, knobs=True)
    paint(m, wood=(36, 28, 26))
    for k in (-1, 0, 1):  # the pointed cut in each panel
        c = MIDDLE + k * 0.87
        m.slab("wood", Polygon([(c - 0.27, 3.33), (c + 0.27, 3.33), (c, 3.43)]), -0.735, -0.72, back=False)
    paint(m, plaster=(222, 219, 211))
    for u0, u1, d in ((2.86, 2.95, 0.04), (2.95, 3.06, 0.1), (5.9, 5.98, 0.05), (5.98, 6.1, 0.12)):
        m.box("plaster", 0, f.length, u0, u1, -d, 0.0, "k")
    for t in (3.75, 6.35, 9.7, 13.65, 17.2, 20.2):  # leaves of white stucco
        for s in (-1, 1):
            m.slab("plaster", Polygon([(t, 5.62), (t + s * 0.1, 5.75), (t + s * 0.2, 5.68), (t + s * 0.18, 5.52), (t + s * 0.06, 5.42), (t + s * 0.15, 5.2), (t + s * 0.02, 5.05), (t, 5.2)]), -0.05, 0.0, back=False)
    paint(m, plaster=(150, 142, 128))
    for c, half, u0, spring, rise in [(c, 0.5, 3.2, 5.05, 0.5) for c in UPPER] + [(MIDDLE, 0.6, 3.2, 5.1, 0.55)] + [(c, 0.62, f.street(c) + 1.0, f.street(c) + 2.05, 0.6) for c in LOWER]:
        for a in np.linspace(0.12, np.pi - 0.12, 10):  # joints between the stones of each arch
            p, q = (np.array([c + (half + x) * np.cos(a), spring + (rise + x) * np.sin(a)]) for x in (0.03, 0.22))
            w = np.array([-(q - p)[1], (q - p)[0]]) * 0.07
            m.slab("plaster", Polygon([p - w, q - w, q + w, p + w]), -0.053, -0.05, back=False)
    eave(m, 0.0, f.length, f.top, 1.1, 0.12, (238, 236, 230), inside=0.2)
    paint(m, wood=(142, 50, 42))
    m.box("wood", 0, f.length, f.top - 0.13, f.top + 0.02, -1.16, -1.13, "k")


def _arched_front():
    rim = {"arched": 0.5, "frame": "plaster", "tone": STUCCO, "wide": 0.25}
    below = {**rim, "arched": 0.6, "wide": 0.24}
    red = (142, 32, 34)
    return {
        "name": "Plateros 349, arches and a turned balcony",
        "photos": ["Balcony - Calle Plateros 349 - Cusco - Peru - brown.jpg", "Calle Plateros - Cusco - Peru - view towards Plaza Haukaypata.jpg"],
        "line": ((-146.22, 13.66), (-162.28, 28.30)),
        "eave": 6.85,
        "eaves": None,
        "wall": WHITE,
        "joinery": DARK,
        "base": "smooth",
        "high": 1.15,
        "base_tone": (172, 173, 168),
        "openings": [
            *(("window", c, 1.0, 3.2, 5.55, DARK, {**rim, "panes": (2, 4)}) for c in UPPER),
            ("window", MIDDLE, 1.2, 3.2, 5.65, DARK, {**rim, "arched": 0.55, "panes": (2, 3)}),
            *(("shop", c, 1.2, 0, 2.65, (60, 44, 38), {**below, "inside": k}) for k, c in enumerate(LOWER[:4])),
            ("door", LOWER[4], 1.2, 0, 2.65, red, below),
            ("grille", LOWER[5], 1.25, 0.35, 2.65, red, {**below, "from": "street", "panes": (3, 4)}),
        ],
        "draw": _arched_house,
        "flat": [(MIDDLE - 1.35, MIDDLE + 1.35, 2.98, 4.18, DARK, 0.72), (0, 21.7, 6.72, 7.0, (150, 98, 74), 1.1), (0, 21.7, 2.86, 3.06, (206, 204, 198), 0.08)],
    }


# ---------------------------------------------------------------- further up: three storeys with two blue galleries, then the long white house

SKY, DUSK, BRONZE, GOLD = (78, 118, 148), (42, 56, 82), (134, 84, 50), (166, 138, 78)
BAYS = (1.6, 4.0, 6.5)


def _three_storeys(m, f):
    length, top = f.length, 9.4
    heads = [arch(c, 0.45, 8.35, 0.4, 6.9) for c in BAYS]
    above(m, f, 0.0, length, top, (232, 226, 208), [*heads, *(hole(c, 0.95, 3.35, 5.8) for c in BAYS)], ridge=top + 1.7, depth=3.8)
    paint(m, wood=DUSK)
    for c, head in zip(BAYS, heads):
        m.slab("glass", head, 0.12, 0.13, back=False)
        m.slab("wood", head.difference(arch(c, 0.37, 8.35, 0.32, 6.8)), 0.06, 0.12, back=False)
        m.box("wood", c - 0.03, c + 0.03, 6.9, 8.7, 0.08, 0.12, "kbu")
        m.box("wood", c - 0.4, c + 0.4, 8.3, 8.37, 0.08, 0.12, "klr")
    balustrade(m, 0.15, length - 0.1, 3.25, 4.5, 0.95, SKY, panels=5, board=0.32, gap=0.21, knobs=True)
    balustrade(m, 0.15, length - 0.1, 6.8, 7.9, 0.95, DUSK, panels=5, board=0.3, gap=0.21)
    for t in np.linspace(0.2, length - 0.15, 4):  # columns with brackets carry the roof
        m.turned("wood", t, -0.9, [(0.07, 7.9), (0.1, 8.0), (0.07, 8.1), (0.06, 8.85), (0.1, 8.95), (0.1, 9.1)], 7)
        m.slab("wood", Polygon([(t - 0.42, 9.22), (t - 0.3, 9.04), (t - 0.08, 8.9), (t + 0.08, 8.9), (t + 0.3, 9.04), (t + 0.42, 9.22)]).intersection(box(0, 8, length, 10)), -0.95, -0.85)
    m.box("wood", 0, length, 9.22, 9.34, -0.98, -0.82)
    paint(m, plaster=(214, 206, 184))
    for u in np.arange(0.35, 3.15, 0.4):  # joints of the block-work
        for a, b in ((0, 0.75), (2.45, 3.15), (4.85, 5.7), (7.3, length)):
            m.box("plaster", a, b, u, u + 0.025, -0.012, 0.0, "lrk")
    eave(m, -0.3, length + 0.3, top, 1.45, 0.05, DUSK, SKY, inside=0.3, gap=0.75)


def _three_front():
    head = {"arched": 0.5, "wide": 0.2, "tone": (118, 104, 96)}
    return {
        "name": "Plateros, three storeys with blue galleries",
        "photos": ["Calle Plateros - Cusco - Peru - at night.jpg", "Inca Road.jpg", "Strato Plateros en Kusko 02.jpg"],
        "line": ((-199.2, 76.1), (-193.24, 70.47)),
        "eaves": None,
        "wall": (232, 226, 208),
        "joinery": DUSK,
        "high": 0,
        "openings": [
            *(("window", c, 0.95, 3.35, 5.8, DUSK, {"frame": None, "panes": (2, 4)}) for c in BAYS),
            *(("shop", c, 1.15, 0, 2.85, (54, 44, 40), {**head, "inside": k}) for k, c in enumerate(BAYS[:2])),
            ("shop", BAYS[2], 1.2, 0, 2.6, (54, 44, 40), {"frame": None, "inside": 0}),
        ],
        "draw": _three_storeys,
        "flat": [(0, 8.2, 6, 9.4, (232, 226, 208), 0.01), (0.15, 8.1, 3.25, 4.5, SKY, 0.95), (0.15, 8.1, 6.8, 7.9, DUSK, 0.95), (0, 8.2, 9.3, 9.65, (120, 78, 58), 1.45), *((c - 0.45, c + 0.45, 7.9, 8.7, (50, 62, 80), 0.03) for c in BAYS)],
    }


def _low_front():
    stone = {"tone": (104, 92, 84), "wide": 0.22}
    return {
        "name": "Plateros, low white house beside the blue galleries",
        "photos": ["Calle Plateros - Cusco - Peru - at night.jpg", "Strato Plateros (Kusko) 03.jpg", "Strato Plateros (Kusko) 04.jpg"],
        "line": ((-204.86, 81.31), (-199.6, 76.3)),
        "eave": 5.0,
        "wall": (232, 230, 226),
        "joinery": (76, 56, 44),
        "high": 0,
        "bands": [(0, 7.26, -0.7, 0.95, 0.03, "plaster", (106, 99, 96))],
        "openings": [
            ("door", 1.0, 1.1, 0, 2.25, (70, 54, 46), stone),
            ("door", 3.55, 1.0, 0, 2.45, (212, 196, 142), stone),
            ("shop", 6.45, 1.0, 0, 2.6, (150, 96, 48), {**stone, "inside": 1}),
        ],
    }


def _iron_balcony(m, c, wide, u0, u1, colour, iron, reach=0.6):
    """Stout turned posts with balls on them, iron scrolls between, a moulded floor."""
    paint(m, wood=colour, metal=iron)
    a, b = c - wide / 2, c + wide / 2
    for k, (low, high) in enumerate(((0, 0.12), (0.12, 0.24), (0.24, 0.34))):
        out = 0.05 * k - 0.05
        m.box("wood", a - out, b + out, u0 + low, u0 + high, -reach - out, 0.0, "k")
    low, rail = u0 + 0.34, u1 - 0.1
    m.box("wood", a, b, rail, u1, -reach - 0.03, -reach + 0.09)
    for t in (a + 0.06, b - 0.06):
        m.box("wood", t - 0.05, t + 0.05, rail, u1, -reach + 0.09, 0.0, "fk")
        m.turned("wood", t, -reach + 0.04, [(0.1, low), (0.1, low + 0.14), (0.065, low + 0.2), (0.08, low + 0.3), (0.06, rail - 0.1), (0.1, rail), (0.1, u1 + 0.03), (0.04, u1 + 0.07), (0.1, u1 + 0.14), (0.1, u1 + 0.2), (0.03, u1 + 0.27)], 8)
        for d in np.arange(-reach + 0.2, -0.05, 0.15):
            m.box("metal", t - 0.01, t + 0.01, low, rail, d, d + 0.02, "bu")
    bays = 3
    for k in range(bays):
        p, q = (a + 0.16 + (b - a - 0.32) * x / bays for x in (k, k + 1))
        if k:
            spindle(m, p, -reach + 0.04, low, rail, 0.045, 6)
        t, u, h = (p + q) / 2, (low + rail) / 2, (rail - low) / 2
        rings = [Point(t, u + s * h * 0.56).buffer(h * 0.4, 2) for s in (-1, 1)] + [Point(t + s * (q - p) * 0.27, u).buffer((q - p) * 0.19, 2) for s in (-1, 1)]
        m.slab("metal", unary_union([x.difference(x.buffer(-0.035)) for x in rings]), -reach + 0.03, -reach + 0.05)
        for x in (p + 0.07, q - 0.07):
            m.box("metal", x - 0.01, x + 0.01, low, rail, -reach + 0.03, -reach + 0.05, "bu")


# On the left part and the right part of the white house: middle, colours.
LEFT, RIGHT = ((3.5, BRONZE), (9.3, BRONZE), (14.7, SKY), (19.0, SKY), (23.5, SKY)), ((2.5, (232, 231, 226)), (8.9, (232, 231, 226)))
IRON = (62, 56, 54)


def _white_left(m, f):
    for c, colour in LEFT:
        _iron_balcony(m, c, 2.7, 3.0, 4.45, colour, IRON)
    paint(m, plaster=(224, 220, 208))
    m.box("plaster", 0, f.length, f.top - 0.22, f.top - 0.06, -0.12, 0.0, "k")
    eave(m, 0.0, f.length, f.top, 1.15, 0.05, (222, 216, 200), inside=0.2)


def _white_right(m, f):
    top = 7.5
    above(m, f, 0.0, f.length, top, WHITE, ends=(True, False))
    for c, colour in RIGHT:
        _iron_balcony(m, c, 2.9, 3.45, 4.9, colour, GOLD)
    paint(m, plaster=(226, 224, 216), wood=(112, 88, 54))
    m.box("plaster", 0, f.length, top - 0.22, top - 0.06, -0.12, 0.0, "k")
    m.box("wood", 10.5, 11.9, 6.62, 6.76, -0.12, 0.0, "k")
    eave(m, 0.0, f.length, top, 1.15, 0.05, DUSK, (54, 76, 112), inside=0.3, gap=0.45)


def _white_fronts():
    stone = {"frame": "stone", "tone": (112, 100, 94), "wide": 0.2}
    common = {"photos": ["Inca Road.jpg", "Strato Plateros en Kusko 01.jpg", "Calle Plateros - Cusco - Peru - at night.jpg"], "eaves": None, "wall": WHITE, "base": "smooth", "high": 0.8, "base_tone": (104, 94, 90)}
    leaf = lambda c, colour, u0, u1: ("window", c, 1.05, u0, u1, colour, {"frame": "wood", "wide": 0.08, "panes": (2, 4)})
    dark = (66, 50, 44)
    return [
        {
            **common,
            "name": "Plateros, white house with white balconies",
            "line": ((-174.13, 52.45), (-163.8, 42.7)),
            "joinery": dark,
            "openings": [
                *(leaf(c, (112, 88, 54), 3.75, 5.95) for c, _ in RIGHT),
                ("window", 11.2, 1.05, 4.4, 6.6, (112, 88, 54), {"frame": "wood", "wide": 0.1, "panes": (2, 5)}),
                ("shop", 7.3, 1.25, 0, 2.5, dark, {**stone, "inside": 1}), ("door", 11.0, 1.25, 0, 2.5, dark, stone),
            ],
            "draw": _white_right,
            "flat": [*((c - 1.45, c + 1.45, 3.45, 4.9, colour, 0.6) for c, colour in RIGHT), (0, 14.2, 7.45, 7.75, (120, 78, 58), 1.15), (0, 14.2, 7.0, 7.45, WHITE, 0.01)],
        },
        {
            **common,
            "name": "Plateros, white house with blue and brown balconies",
            "line": ((-193.24, 70.47), (-174.13, 52.45)),
            "eave": 6.65,
            "joinery": dark,
            "openings": [
                *(leaf(c, dark if colour is BRONZE else DUSK, 3.3, 5.5) for c, colour in LEFT),
                *(("shop", c, 1.25, 0, 2.2, dark, {"frame": None, "inside": k % 4}) for k, c in enumerate((1.3, 3.8, 6.7))),
                ("door", 18.0, 1.1, 0, 2.3, dark, {"frame": None}), ("door", 22.1, 1.2, 0, 2.5, dark, stone), ("shop", 25.2, 1.1, 0, 2.3, dark, {"frame": None, "inside": 2}),
            ],
            "draw": _white_left,
            "flat": [*((c - 1.35, c + 1.35, 3.0, 4.45, colour, 0.6) for c, colour in LEFT), (0, 26.2, 6.6, 6.9, (120, 78, 58), 1.15)],
        },
    ]


# ---------------------------------------------------------------- the list


FRONTS = [
    {
        "name": "Calle del Medio 109, side",
        "photos": ["Calle del Medio N.º 109 (Perfil) - Núcleo Histórico.jpg", "Calle del Medio N° 109, Núcleo Histórico (fachada).jpg", "Calle del Medio N.º 109 (fachada 02) - Núcleo Histórico.jpg", "Calle del Medio N.º 109 (detalle 02) - Núcleo Histórico.jpg", "Calle del Medio N.º 109 (detalle 08) - Núcleo Histórico.jpg"],
        "line": ((-61.4, -71.1), MEDIO_END),
        "eaves": None,
        "wall": (238, 217, 172),
        "high": 0,
        "cuts": [box(-1, -5, 18, 12)],
        "draw": _medio,
        "flat": [(13.86, 14.7, -0.6, 2.87, STONE, 0.3), (13.86, 14.7, 2.87, 5.72, (238, 217, 172), 0.3), (13.86, 14.7, 5.7, 5.97, (150, 98, 74), 1.25)],
    },
    {
        "name": "El Mesón, Espaderos",
        "photos": ["Balcones del centro histórico de Cusco 01.jpg", "Calle Espaderos, Cusco.jpg"],
        "line": ((-100.9, -28.6), (-113.5, -38.8)),
        "eaves": None,
        "wall": WHITE,
        "high": 0,
        "cuts": [box(-1, -5, 18, 12)],
        "draw": _meson,
        "flat": [(11.7, 16.2, 3.0, 7.4, WHITE, 0.02), (13.1, 15.6, 4.1, 5.45, WALNUT, 0.6), (13.1, 15.6, 5.45, 7.35, (58, 54, 54), 0.58), (12.78, 14.12, 0, 2.9, (86, 66, 52), 0.03), (11.7, 16.2, 7.37, 7.65, (150, 98, 74), 1.3)],
    },
    _blue_front(),
    _green_front(),
    _whitewashed_front(),
    _three_front(),
    _low_front(),
    *_white_fronts(),
    _arched_front(),
]
