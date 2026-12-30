"""Pieces that several real fronts share. Coordinates as in a front's draw function."""
import numpy as np
from shapely.geometry import Polygon, box

from arcade import arch, linear


def portal(m, c, half, spring, foot=0.0, arched=True, order="pilaster", reach=0.35, tone=None, pediment="triangle", width=None):
    """A carved stone doorway around an opening of half width `half`, arched above `spring`.

    order: pilaster, column or None at the sides. pediment: triangle, curve, broken, flat or None.
    Returns (shape of the opening, height of its top).
    """
    side = width or max(0.55, half * 0.45)
    crown = spring + (half if arched else 0)
    beam = crown + 0.22
    hole = arch(c, half, spring, half, foot - 0.3) if arched else box(c - half, foot - 0.3, c + half, spring)
    colour = None if tone is None else linear(*tone) / linear(138, 122, 111)
    before = m.tint
    m.tint = dict(before) if colour is None else {**before, "smooth": colour}
    w = half + side
    m.slab("smooth", box(c - w, foot - 0.3, c + w, beam).difference(hole), -reach * 0.45, 0.25, back=False)
    ring = (arch(c, half + 0.2, spring, half + 0.2, foot) if arched else box(c - half - 0.16, foot, c + half + 0.16, spring + 0.16)).difference(hole)
    m.slab("smooth", ring, -reach * 0.62, -reach * 0.45, back=False)
    for sign in (-1, 1):
        t = c + sign * (half + side * 0.56)
        r = side * 0.24
        m.box("smooth", t - r * 1.7, t + r * 1.7, foot - 0.3, foot + 0.55, -reach * 1.05, 0.0, "k")
        if order == "column":
            m.turned("smooth", t, -reach * 0.62, [(r * 1.25, foot + 0.55), (r, foot + 0.72), (r * 0.86, beam - 0.3), (r * 1.3, beam - 0.12), (r * 1.4, beam)], 12)
        elif order == "pilaster":
            m.box("smooth", t - r, t + r, foot + 0.55, beam, -reach * 0.8, 0.0, "k")
            m.box("smooth", t - r * 1.35, t + r * 1.35, beam - 0.2, beam, -reach * 0.95, 0.0, "k")
    m.box("smooth", c - w - 0.06, c + w + 0.06, beam, beam + 0.34, -reach * 0.9, 0.0, "k")
    m.box("smooth", c - w - 0.2, c + w + 0.2, beam + 0.34, beam + 0.48, -reach * 1.25, 0.0, "k")
    top, u = beam + 0.48, beam + 0.48
    rise = w * 0.42
    if pediment == "triangle":
        shape = Polygon([(c - w - 0.15, u), (c + w + 0.15, u), (c, u + rise)])
        m.slab("smooth", shape.difference(shape.buffer(-0.14, join_style="mitre")), -reach * 1.1, 0.0)
        m.slab("smooth", shape, -reach * 0.6, 0.0)
        top = u + rise
    elif pediment == "curve":
        shape = arch(c, w * 0.8, u + 0.02, rise * 1.25, u)
        m.slab("smooth", shape.difference(shape.buffer(-0.14)), -reach * 1.1, 0.0)
        m.slab("smooth", shape, -reach * 0.6, 0.0)
        top = u + rise * 1.25
    elif pediment == "broken":
        for sign in (-1, 1):
            m.slab("smooth", Polygon([(c + sign * (w + 0.15), u), (c + sign * w * 0.35, u), (c + sign * w * 0.35, u + rise * 0.9), (c + sign * w * 0.42, u + rise * 0.9)]), -reach * 1.05, 0.0)
        top = u + rise
    m.tint = before
    return hole, top


def leaves(m, hole, c, half, u0, u1, colour, d=0.16, studs=True, metal=(150, 118, 60)):
    """Two wooden door leaves filling an opening of any shape, with rows of studs."""
    before = m.tint
    m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160), "metal": linear(*metal) / linear(235, 235, 235)}
    m.slab("wood", hole.intersection(box(c - half, u0, c + half, u1)), d, d + 0.06, back=False)
    m.box("wood", c - 0.03, c + 0.03, u0, u1 - 0.05, d - 0.025, d, "k")
    if studs:
        inside = hole.buffer(-0.12)
        for t in np.arange(c - half + 0.2, c + half - 0.1, max(0.24, half / 4)):
            for u in np.arange(u0 + 0.3, u1 - 0.1, 0.42):
                if inside.covers(box(t - 0.03, u - 0.03, t + 0.03, u + 0.03)):
                    m.box("metal", t - 0.028, t + 0.028, u - 0.028, u + 0.028, d - 0.03, d, "k")
    m.tint = before


def iron_rail(m, t0, t1, u0, u1, d, gap=0.13, colour=(30, 32, 34)):
    """An iron railing standing at depth d."""
    before = m.tint
    m.tint = {**before, "metal": linear(*colour) / linear(235, 235, 235)}
    for u in (u0 + 0.06, u1):
        m.box("metal", t0, t1, u - 0.02, u + 0.02, d - 0.015, d + 0.015)
    for t in np.arange(t0 + gap / 2, t1, gap):
        m.box("metal", t - 0.008, t + 0.008, u0, u1, d - 0.008, d + 0.008, "bu")
    m.tint = before


def arcade_row(m, centres, half, spring, foot, wall_to, tone=None, depth=0.5, pier=0.22, columns=True):
    """Round arches on columns or piers. Returns their openings, for `cuts`; the wall above has to come from the front."""
    before = m.tint
    colour = {} if tone is None else {"smooth": linear(*tone) / linear(138, 122, 111)}
    m.tint = {**before, **colour}
    holes = [arch(c, half, spring, half, foot) for c in centres]
    for c, hole in zip(centres, holes):
        m.slab("smooth", arch(c, half + 0.24, spring, half + 0.24, spring).difference(hole), -0.05, depth)
    for t in [centres[0] - half - pier, *((a + b) / 2 for a, b in zip(centres, centres[1:])), centres[-1] + half + pier]:
        if columns:
            m.turned("smooth", t, depth / 2, [(pier * 1.3, foot - 0.3), (pier * 1.3, foot + 0.2), (pier, foot + 0.32), (pier * 0.88, spring - 0.3), (pier * 1.25, spring - 0.1), (pier * 1.4, spring)], 12)
        else:
            m.box("smooth", t - pier, t + pier, foot - 0.3, spring, -0.05, depth)
    m.tint = before
    return holes
