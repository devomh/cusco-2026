"""Cuesta del Almirante, Calle Ataúd, Córdoba del Tucumán, Purgatorio: Museo Inka, Colegio San Francisco de Borja, white walls.

Positions and heights of the museum, the school and the house opposite the museum come from solving the cameras of six
photographs against the mapped corners. Heights count from the pavement before the museum's portal (MUSEUM_ZERO) or from
the terrace before the school (SCHOOL_ZERO). The houses along the Cuesta were read off one steep view up the lane:
right order and rhythm, positions within 1 to 2 m. The rest counts from its street, positions are good to about 1 m.
"""
import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from arcade import WOOD, arch, linear

from .parts import iron_rail, leaves

MUSEUM_ZERO = (55.2, 65.9, 0.0)
SCHOOL_ZERO = (17.7, 81.2, 0.0)
HOUSE_ZERO = (38.2, 32.8, 0.0)  # before the stone portal on the Cuesta
CREAM = (238, 224, 184)
YELLOW = (238, 226, 190)
WHITE = (234, 231, 224)
GREEN = (22, 66, 48)
BLUE = (34, 78, 158)
CARVED = (138, 114, 103)  # the brownish andesite of the portal
GREY = (128, 118, 110)
STONE = linear(138, 122, 111)


def _front(name, photos, line, eave, openings=(), **more):
    """openings: (kind, from, to, bottom, top, joinery, look), counted from the front's zero unless look says otherwise."""
    openings = [(kind, (a + b) / 2, b - a, u0, u1, joinery, {"from": "ref", "frame": None, **look}) for kind, a, b, u0, u1, joinery, look in openings]
    return {"name": name, "photos": photos, "line": line, "openings": openings, **({} if eave is None else {"eave": eave}), **more}


def _tone(m, **colours):
    """Set colours as seen in a photo; wood and stone."""
    base = {"wood": WOOD, "smooth": STONE, "stone": linear(126, 112, 102), "metal": linear(235, 235, 235)}
    m.tint = {**m.tint, **{k: linear(*c) / base[k] for k, c in colours.items()}}


def _steps(m, material, t0, t1, *courses, corner=False):
    """A moulding: courses of (bottom, top, how far it stands out). The ends spread as well, all the way where it turns a corner."""
    least = 0 if corner else min(c[2] for c in courses) - 0.02
    for u0, u1, out in courses:
        m.box(material, t0 - out + least, t1 + out - least, u0, u1, -out, 0.05, "k")


def _lamps(m, *spots):
    """Iron street lamps on brackets: (t, height of the lamp's foot)."""
    for t, u in spots:
        m.stamp("lantern", m.lantern, t, u)


def _rosette(m, t, u, r, d, square=False):
    before = m.tint
    m.tint = {**before, "smooth": before["smooth"] * 1.45}
    shape = box(t - r, u - r, t + r, u + r) if square else Point(t, u).buffer(r, 3)
    m.slab("smooth", shape, d - 0.05, d, back=False)
    m.tint = {**before, "smooth": before["smooth"] * 0.8}
    m.slab("smooth", Point(t, u).buffer(r * 0.45, 2), d - 0.09, d - 0.05, back=False)
    m.tint = before


# ---------------------------------------------------------------- Museo Inka, Casa del Almirante

DOOR = (1.82, 3.88, 0.6, 4)  # from, to, threshold, lintel
COLUMNS = (0.95, 4.75)


def _plinth(m, t0, t1):
    _steps(m, "smooth", t0, t1, (-1.05, 0.67, 0.13), (0.67, 0.77, 0.19), (0.77, 0.87, 0.13), corner=True)


def _shield(m, c):
    """Arms in a scrolled frame that fills the space between the pillar and the plaster."""
    carved = m.tint["smooth"]
    edge = [(-1, 6.16), (-0.8, 6.32), (-0.5, 6.2), (0, 6.32), (0.5, 6.2), (0.8, 6.32), (1, 6.16), (0.88, 5.9), (1, 5.55), (0.88, 5.2), (0.6, 5.05), (-0.6, 5.05), (-0.88, 5.2), (-1, 5.55), (-0.88, 5.9)]
    m.slab("smooth", Polygon([(c + 0.47 * t, u) for t, u in edge]), -0.14, 0.0, back=False)
    for t, u in ((-0.37, 6.17), (0.37, 6.17), (-0.36, 5.2), (0.36, 5.2)):  # the rolled ends of the frame
        m.slab("smooth", Point(c + t, u).buffer(0.09, 3), -0.2, -0.14, back=False)
    field = Polygon([(c - 0.3, 6.08), (c + 0.3, 6.08), (c + 0.3, 5.5), (c + 0.18, 5.27), (c, 5.17), (c - 0.18, 5.27), (c - 0.3, 5.5)])
    m.tint["smooth"] = carved * 0.72
    m.slab("smooth", field.buffer(0.045, join_style="mitre"), -0.17, -0.14, back=False)
    m.tint["smooth"] = carved * 1.12
    m.slab("smooth", field, -0.2, -0.17, back=False)
    for i in (-1, 1):
        for j in (0, 1):  # quarterings
            m.tint["smooth"] = carved * (0.8 if (i > 0) == bool(j) else 1.35)
            m.box("smooth", c + i * 0.14 - 0.1, c + i * 0.14 + 0.1, 5.46 + j * 0.31, 5.72 + j * 0.31, -0.23, -0.2, "k")
    m.tint["smooth"] = carved


def _museum_portal(m, f):
    _tone(m, smooth=CARVED, stone=(136, 113, 102))
    a, b, sill, lintel = DOOR
    middle = (a + b) / 2
    hole = box(a, sill, b, lintel)
    # Ashlar around the doorway, ending in a ragged edge on the right.
    edge = [(7.15, 4.73), (7.3, 4.15), (7.42, 3.65), (7.62, 3.15), (7.7, 2.35), (7.7, -0.65)]
    m.slab("stone", Polygon([(-0.1, -1.25), (-0.1, 4.73), *edge]).difference(box(a, -1.25, b, lintel)), -0.1, 0.0, back=False)
    _plinth(m, 0.0, 0.4)
    for k, tread in enumerate((0.34, 0.0)):
        m.box("smooth", a - 0.05, b + 0.05, -0.75, sill - 0.22 * (1 - k), -tread, 0.3, "k")
    m.slab("smooth", box(a - 0.15, sill, b + 0.15, lintel + 0.15).difference(hole), -0.12, 0.4)
    leaves(m, hole, middle, (b - a) / 2, sill, lintel, (20, 74, 46), 0.24, studs=False)
    _tone(m, wood=(18, 62, 40), metal=(96, 92, 70))
    for u in np.linspace(sill + 0.1, lintel - 0.1, 7):  # rails with big studs
        m.box("wood", a, b, u - 0.05, u + 0.05, 0.2, 0.24, "k")
        for t in np.linspace(a + 0.12, b - 0.12, 8):
            m.box("metal", t - 0.035, t + 0.035, u - 0.035, u + 0.035, 0.15, 0.2, "k")
    # Pedestals with their plinths; between them and the door the lower order of jambs.
    for c, inner in zip(COLUMNS, ((1.22, a), (b, 4.48))):
        m.box("smooth", c - 0.43, c + 0.43, -0.95, 0.67, -0.43, 0.0, "k")
        _steps(m, "smooth", c - 0.36, c + 0.36, (0.67, 0.79, 0.44), (0.79, 0.87, 0.4))
        m.box("smooth", c - 0.32, c + 0.32, 0.87, 1.49, -0.35, 0.0, "k")
        _rosette(m, c, 1.18, 0.2, -0.35)
        _steps(m, "smooth", c - 0.32, c + 0.32, (1.49, 1.57, 0.4), (1.57, 1.65, 0.44), (1.65, 1.73, 0.45))
        m.box("smooth", c - 0.3, c + 0.3, 1.73, 1.85, -0.45, 0.0, "k")
        # Fluted column with its capital.
        m.turned("smooth", c, -0.17, [(0.28, 1.85), (0.28, 1.93), (0.25, 1.99), (0.245, 2.25), (0.21, 3.9), (0.25, 3.95), (0.25, 4.02), (0.21, 4.05), (0.22, 4.2), (0.33, 4.47), (0.3, 4.51)], 16)
        for k in range(7):
            angle = np.pi * (1 + (k + 0.5) / 7)
            x, z = c + 0.232 * np.cos(angle), -0.17 + 0.232 * np.sin(angle)
            m.box("smooth", x - 0.014, x + 0.014, 2.25, 3.87, z - 0.012, z + 0.012, "ubk")
        for t in (-0.26, 0.0, 0.26):  # leaves of the capital
            m.box("smooth", c + t - 0.07, c + t + 0.07, 4.2, 4.55, -0.53, -0.3, "k")
        p, q = inner
        m.box("smooth", p, q, -0.95, 0.67, -0.3, 0.0, "k")
        m.box("smooth", p, q, 0.67, 0.87, -0.34, 0.0, "k")
        m.box("smooth", p, q, 0.87, 1.49, -0.22, 0.0, "k")
        _rosette(m, (p + q) / 2, 1.18, 0.18, -0.22)
        m.box("smooth", p, q, 1.49, 1.73, -0.34, 0.0, "k")
        m.box("smooth", p, q, 1.73, 3.77, -0.16, 0.0, "k")
        for k in range(6):
            _rosette(m, (p + q) / 2, 1.97 + k * 0.31, 0.1, -0.16, k % 2 == 0)
        _steps(m, "smooth", p + 0.03, q - 0.03, (3.77, 3.85, 0.2), (3.85, 3.92, 0.24), (3.92, lintel, 0.3))
        _steps(m, "smooth", c - 0.32, c + 0.32, (4.55, 4.7, 0.5), (4.7, 4.83, 0.55), (4.83, 4.95, 0.62), (4.95, 5.05, 0.68))
    m.box("smooth", 1.3, 4.4, lintel, 4.57, -0.18, 0.0, "k")
    for k in range(8):
        _rosette(m, 1.5 + k * (2.7 / 7), 4.3, 0.1, -0.18, k % 2 == 1)
    _steps(m, "smooth", 0.0, 7.1, (4.7, 4.81, 0.16), (4.81, 4.92, 0.24), (4.92, 5.03, 0.3), corner=True)
    # Two shields, a pillar and the bust under its shell.
    for c in (2.22, 3.48):
        _shield(m, c)
    m.box("smooth", 2.6, 3.1, 5.05, 6.3, -0.08, 0.0, "k")
    _steps(m, "smooth", 2.72, 2.98, (5.05, 5.25, 0.22), (5.25, 5.47, 0.17), (5.47, 5.55, 0.24), (5.55, 6.25, 0.16), (6.25, 6.37, 0.25))
    m.box("smooth", 2.2, 3.35, 6.25, 7.1, -0.06, 0.0, "k")
    m.box("smooth", 2.55, 3.3, 7.1, 8, -0.06, 0.0, "k")
    m.turned("smooth", middle + 0.05, -0.08, [(0.1, 6.37), (0.36, 6.55), (0.38, 6.75), (0.26, 6.9), (0.1, 6.95), (0.1, 7.03), (0.16, 7.15), (0.15, 7.3), (0.05, 7.4)], 12)
    carved = m.tint["smooth"]
    m.tint["smooth"] = carved * 1.35
    for k in range(9):
        w = np.pi * (0.08 + 0.84 * k / 8)
        ray = np.array([np.cos(w), np.sin(w)])
        side = np.array([-ray[1], ray[0]]) * 0.05
        p, q = np.array([middle + 0.05, 7.2]) + ray * 0.2, np.array([middle + 0.05, 7.2]) + ray * (0.42 + 0.33 * np.sin(w))
        m.slab("smooth", Polygon([p - side * 0.4, q - side, q + side, p + side * 0.4]), -0.13, -0.06, back=False)
    m.tint["smooth"] = carved
    _steps(m, "smooth", 2.45, 3.4, (8, 8.12, 0.14), (8.12, 8.25, 0.22))
    # Candelabra on the columns, and the string at the foot of the corner window.
    for c in COLUMNS:
        _steps(m, "smooth", c - 0.2, c + 0.2, (5.05, 5.37, 0.2), (5.37, 5.47, 0.26))
        m.turned("smooth", c, -0.12, [(0.14, 5.47), (0.26, 5.7), (0.29, 5.95), (0.22, 6), (0.24, 6.1), (0.14, 6.15), (0.24, 6.35), (0.22, 6.55), (0.13, 6.95), (0.2, 7.07), (0.24, 7.23)], 10)
    for p, q in ((0.0, 2.2), (3.42, 6.25)):
        _steps(m, "smooth", p, q, (7.23, 7.32, 0.12), (7.32, 7.43, 0.2), corner=True)
    _steps(m, "smooth", 4.45, 5.05, (7.25, 7.35, 0.3), (7.35, 7.49, 0.38))
    _corner_window(m, 1.0, 1.44)
    # Inside of the little loggia, seen through both openings, and the figure at the corner.
    _tone(m, wood=(66, 52, 42))
    m.tint["plaster"] = np.full(3, 0.32)
    m.box("plaster", 1.05, 1.15, 7.35, 9.75, 0.2, 1.5, "rbu")
    m.box("plaster", -0.1, 1.1, 7.35, 9.75, 1.42, 1.5, "kbu")
    m.box("wood", -0.1, 1.1, 9.73, 9.8, 0.0, 1.5, "u")
    m.box("smooth", -0.1, 1.1, 7.3, 7.47, 0.0, 1.5, "b")
    m.turned("smooth", 0.13, 0.13, [(0.17, 7.43), (0.19, 7.65), (0.13, 8.05), (0.12, 8.25), (0.17, 8.45), (0.19, 8.7), (0.09, 8.81), (0.07, 8.85), (0.12, 8.95), (0.13, 9.11), (0.18, 9.21), (0.21, 9.37)], 12)
    m.box("smooth", 0.0, 0.3, 9.37, 9.65, 0.0, 0.3)
    m.box("smooth", -0.12, 0.2, 6.8, 7.25, -0.14, 0.2, "k")  # bracket under it
    m.box("smooth", 1.1, 1.45, 6.85, 7.25, -0.16, 0.0, "k")
    # The mullioned window: two small arches, scrolled frame, cornice and iron rail.
    c = 10.95
    mullioned = _mullioned(c)
    frame = box(c - 0.72, 8.3, c + 0.72, 10.25).difference(mullioned)
    m.slab("smooth", frame, -0.08, 0.16)
    m.box("smooth", c - 0.05, c + 0.05, 8.4, 9.6, -0.06, 0.1)
    m.box("glass", c - 0.6, c + 0.6, 8.35, 10.15, 0.2, 0.22, "k")
    _steps(m, "smooth", c - 0.75, c + 0.75, (10.25, 10.37, 0.12), (10.37, 10.49, 0.22))
    _steps(m, "smooth", c - 0.72, c + 0.72, (8.15, 8.3, 0.3))
    iron_rail(m, c - 0.85, c + 0.85, 8.3, 8.95, -0.32)
    for t in (c - 0.85, c + 0.85):
        m.box("metal", t - 0.012, t + 0.012, 8.92, 8.96, -0.32, 0.0, "fk")


def _corner_window(m, p, q):
    """The pillar, lintel and cornice of one side of the corner window; the corner itself is at t = 0 of the portal's front."""
    _steps(m, "smooth", p, q, (7.43, 7.6, 0.1), (7.6, 7.75, 0.06))
    m.box("smooth", p + 0.03, q - 0.03, 7.75, 8.25, -0.12, 0.2)
    _steps(m, "smooth", p, q, (8.25, 8.37, 0.14))
    m.box("smooth", p + 0.08, q - 0.08, 8.37, 9.2, -0.08, 0.2)
    _steps(m, "smooth", p, q, (9.2, 9.33, 0.12), (9.33, 9.47, 0.18))
    lo, hi = min(p, 0.0) if p < 5 else p, q if p < 5 else 17.56
    m.box("smooth", lo, hi, 9.47, 10.11, -0.07, 0.2)
    c = (lo + hi) / 2
    m.slab("smooth", Polygon([(c - 0.62, 9.6), (c - 0.3, 10.05), (c + 0.3, 10.05), (c + 0.62, 9.6), (c + 0.3, 9.7), (c - 0.3, 9.7)]), -0.13, -0.07, back=False)
    left, right = (lo, hi + 0.45) if p < 5 else (lo - 0.2, hi)
    _steps(m, "smooth", left, right, (10.11, 10.25, 0.12), (10.25, 10.39, 0.2), (10.39, 10.55, 0.3), corner=True)
    rail = (0.25, p) if p < 5 else (q, 17.3)
    iron_rail(m, *rail, 7.47, 8.3, 0.08, 0.1)


def _mullioned(c):
    return unary_union([arch(c + s * 0.29, 0.24, 9.6, 0.24, 8.4) for s in (-1, 1)])


def _museum_side(m, f):
    _tone(m, smooth=CARVED, stone=(136, 113, 102))
    end = 17.56
    m.slab("stone", Polygon([(end - 1.83, -1.05), (end + 0.09, -1.05), (end + 0.09, 4.73), (end - 1.75, 4.73), (end - 1.75, 3.35), (end - 1.83, 2.95)]), -0.1, 0.0, back=False)
    _plinth(m, end - 1.8, end)
    _steps(m, "smooth", end - 3.6, end, (4.7, 4.81, 0.16), (4.81, 4.92, 0.24), (4.92, 5.03, 0.3), corner=True)
    m.slab("rubble", Polygon([(0, 0.9), (end - 1.8, -0.8), (end - 1.8, 2.35), (10.8, 2.3), (6, 2.45), (0, 2.65)]), -0.07, 0.0, back=False)
    _steps(m, "smooth", end - 2.3, end, (7.23, 7.32, 0.12), (7.32, 7.43, 0.2), corner=True)
    m.box("smooth", end - 1.75, end - 1.4, 6.85, 7.25, -0.16, 0.0, "k")
    _corner_window(m, end - 1.75, end - 1.3)
    _lamps(m, (11.75, 5.2))
    # The boarded green balcony: a closed parapet of small panels on joists, a door behind.
    _tone(m, wood=GREEN)
    a, b, floor, rail, reach = 4.3, 6.55, 6.37, 7.7, 0.8
    m.box("wood", a, b, floor, floor + 0.1, -reach, 0.0, "k")
    m.box("wood", a, b, floor + 0.1, rail, -reach, -reach + 0.05)
    for t in (a, b - 0.05):
        m.box("wood", t, t + 0.05, floor + 0.1, rail, -reach, 0.0, "fk")
    m.box("wood", a - 0.05, b + 0.05, rail, rail + 0.08, -reach - 0.05, -reach + 0.1)
    for i in range(6):
        for j in range(3):
            w, h = (b - a) / 6, (rail - floor - 0.1) / 3
            t, u = a + (i + 0.5 * (j % 2)) * w, floor + 0.1 + j * h
            m.box("wood", t + 0.04, min(t + w, b) - 0.04, u + 0.05, u + h - 0.05, -reach - 0.035, -reach, "k")
    for t in np.linspace(a + 0.1, b - 0.1, 7):
        m.box("wood", t - 0.05, t + 0.05, floor - 0.16, floor, -reach + 0.08, 0.0, "uk")
    for i in range(3):
        for j in range(3):
            t, u = 4.95 + i * 0.32, 7.75 + j * 0.64
            m.box("wood", t + 0.04, t + 0.28, u + 0.05, u + 0.58, 0.02, 0.08, "k")


BIG = (16.95, 20.1, 6.17, 9.41)  # the wide window with shutters


def _museum_window(m, f):
    _lamps(m, (7.3, 7.1))
    _tone(m, wood=GREEN)
    a, b, u0, u1 = BIG
    p, q = a + 0.9, b - 0.85
    for s0, s1 in ((a, p), (q, b)):
        m.box("wood", s0, s1, u0, u1, 0.06, 0.12, "k")
        for k in range(4):
            h = (u1 - u0) / 4
            m.box("wood", s0 + 0.09, s1 - 0.09, u0 + k * h + 0.08, u0 + (k + 1) * h - 0.08, 0.02, 0.06, "k")
    m.box("wood", a - 0.05, b + 0.05, u1, u1 + 0.07, -0.05, 0.1, "k")
    m.box("wood", p, q, u1 - 0.18, u1, 0.06, 0.12, "k")
    m.box("glass", p, q, u0, u1, 0.17, 0.18, "k")
    for u in (u0 + 1.05, u0 + 2.05, u0 + 0.02):
        m.box("wood", p, q, u - 0.05, u + 0.05, 0.06, 0.16, "k")
    for t in np.linspace(p + 0.08, q - 0.08, 9):
        m.box("wood", t - 0.03, t + 0.03, u0, u0 + 1.0, 0.06, 0.12, "bu")


INKA = ["Fachada del Museo Inka 01.jpg", "Fachada del Museo Inka 02.jpg", "Fuente Colegio San Francisco de Borja 01.jpg", "Fuente Colegio San Francisco de Borja 02.jpg", "Calle Ataud.jpg", "Cuesta del Almirante - memoria colonial, Centro Histórico de Cusco.jpg"]
_glazed = {"panes": (2, 3)}
_palace = {"wall": CREAM, "joinery": GREEN, "base": "rubble", "datum": MUSEUM_ZERO, "eaves": {"reach": 1.15, "pitch": 0.2, "boards": (171, 142, 92), "beams": (160, 128, 80)}}
MUSEUM = [
    _front(
        "Museo Inka, portal", INKA, ((52.3, 65.2), (67.8, 72.0)), 11.75, **_palace, high=2.0,
        openings=[("grille", 7.68, 8.22, 4.85, 5.75, GREEN, {"frame": "wood", "tone": GREEN, "wide": 0.06})],
        cuts=[box(DOOR[0] - 0.1, -1.25, DOOR[1] + 0.1, DOOR[3] + 0.1), box(-0.01, 7.43, 1.03, 9.7), *_mullioned(10.95).geoms],
        draw=_museum_portal,
        flat=[(0, 7.4, -0.9, 4.73, (120, 100, 92), 0.1), (0, 7.4, 4.7, 5.05, CARVED, 0.3), (*DOOR, (20, 74, 46), 0.14), (0.62, 1.28, -0.9, 4.75, CARVED, 0.4), (4.42, 5.08, -0.25, 4.75, CARVED, 0.4), (1.75, 3.95, 5.05, 6.25, CARVED, 0.1), (2.4, 3.3, 6.25, 8.25, CARVED, 0.1), (0.75, 1.15, 5.05, 7.25, CARVED, 0.1), (4.55, 4.95, 5.05, 7.25, CARVED, 0.1), (0, 2.2, 7.23, 7.43, CARVED, 0.2), (3.42, 6.25, 7.23, 7.43, CARVED, 0.2), (0.0, 1.0, 7.43, 9.5, (46, 38, 34), 0.05), (1.0, 1.44, 7.43, 9.5, CARVED, 0.1), (0, 1.9, 9.47, 10.55, CARVED, 0.2), (10.2, 11.7, 8.15, 10.45, CARVED, 0.1), (10.42, 11.48, 8.4, 9.75, (40, 42, 44), 0.14)],
    ),
    _front(
        "Museo Inka, Calle Ataúd", INKA, ((43.5, 80.4), (52.3, 65.2)), 11.75, **_palace, high=1.2,
        openings=[("shutter", 4.85, 6.0, 6.47, 9.71, GREEN, {})],
        cuts=[box(16.26, 7.43, 17.57, 9.7)],
        draw=_museum_side,
        flat=[(15.75, 17.56, -0.9, 4.73, (120, 100, 92), 0.1), (13.96, 17.56, 4.7, 5.05, CARVED, 0.3), (15.26, 17.56, 7.23, 7.43, CARVED, 0.2), (15.81, 16.26, 7.43, 9.5, CARVED, 0.1), (16.26, 17.5, 7.43, 9.5, (46, 38, 34), 0.05), (15.6, 17.56, 9.47, 10.55, CARVED, 0.2), (4.3, 6.55, 6.25, 7.75, GREEN, 0.8), (6, 15.75, -0.5, 2.35, (134, 120, 104), 0.07)],
    ),
    _front(
        "Museo Inka, Calle Ataúd, upper part", INKA, ((33.3, 98.0), (43.5, 80.4)), 11.75, **_palace, high=1.3,
        openings=[
            ("grille", 16.3, 17.5, 3.65, 5.35, GREEN, {}), ("shutter", 10.1, 11.4, 6.98, 8.7, GREEN, {}), ("grille", 9.9, 11.0, 3.8, 5.25, GREEN, {}),
            ("window", 4.4, 5.3, 7.45, 8.7, (40, 48, 44), _glazed), ("grille", 4.4, 5.3, 4.8, 5.9, (40, 48, 44), {}),
        ],
        cuts=[box(BIG[0], BIG[2], BIG[1], BIG[3])],
        draw=_museum_window,
        flat=[(*BIG, GREEN), (BIG[0] + 0.95, BIG[1] - 0.9, BIG[2] + 1.1, BIG[3] - 0.2, (120, 130, 128), 0.15)],
    ),
    # Only the end next to the museum can be seen in a photograph.
    _front(
        "Calle Ataúd, house above the museum", INKA[3:4], ((30.3, 103.1), (33.3, 98.0)), 11.0, wall=(236, 218, 172), joinery=(70, 48, 38), datum=MUSEUM_ZERO,
        openings=[("window", 2.5, 3.45, 8.15, 10.2, (70, 48, 38), _glazed), ("grille", 2.6, 3.4, 6.55, 7.45, (50, 44, 40), {})],
    ),
]


# ---------------------------------------------------------------- the house opposite the museum

RAISED = 3.85  # up to here the Inca-style wall reaches higher, over the first doorway
WALLED = (112, 93, 82)


def _stone_foot(m, f):
    m.tint["inca"] = linear(*WALLED) / linear(114, 100, 92)
    wall = box(0, -1, RAISED, 4.23).union(box(RAISED - 0.01, -1, f.length, 3.55))
    doors = [box(a, -2, b, u + f.street((a + b) / 2)) for a, b, u in ((0.5, 2.1, 3.3), (5.5, 6.65, 2.45))]
    m.slab("inca", wall.difference(unary_union(doors)), -0.08, 0.0, back=False)
    for (a, b, u), wide in zip(((0.5, 2.1, 3.3), (5.5, 6.65, 2.45)), (0.12, 0.3)):  # lintels of one block
        top = u + f.street((a + b) / 2)
        m.box("smooth", a - wide, b + wide, top, top + 0.36, -0.1, 0.0, "k")
        for t0, t1 in ((a, a + 0.03), (b - 0.03, b)):  # stone jambs, not plaster
            m.box("smooth", t0, t1, f.street((t0 + t1) / 2), top, -0.08, 0.2, "kbu")
        m.box("smooth", a, b, top - 0.03, top, -0.08, 0.2, "ku")
    # The passage behind the first doorway.
    a, b, low = 0.5, 2.1, f.street(1.3) + 0.2
    m.tint["plaster"] = np.full(3, 0.05)
    m.box("plaster", a - 0.2, a, low, low + 3.3, 0.2, 1.6)
    m.box("plaster", b, b + 0.2, low, low + 3.3, 0.2, 1.6)
    m.box("plaster", a, b, low + 3.15, low + 3.4, 0.2, 1.6)
    m.box("plaster", a, b, low, low + 3.3, 1.6, 1.7, "k")
    m.box("smooth", a - 0.1, b + 0.1, low - 0.7, low + 0.05, -0.12, 1.6, "k")


CASONA = [
    _front(
        "House opposite the Museo Inka", [INKA[2], INKA[5]], ((63.3, 65.0), (57.4, 58.7)), 7.5, wall=(232, 226, 212), joinery=(92, 48, 34), base="inca", base_tone=WALLED, high=0.5, datum=MUSEUM_ZERO,
        eaves={"boards": (226, 218, 200), "beams": (92, 54, 42)},
        openings=[
            ("french", 0.7, 2.05, 4.7, 6.8, (92, 48, 34), {"rail": "wood", "reach": 0.1, "side": 0.0, "high": 1.0, "panes": (2, 4)}),
            ("window", 4.85, 5.65, 5.7, 6.65, (62, 44, 36), {"panes": (2, 2)}), ("window", 6.95, 7.72, 5.67, 6.63, (62, 44, 36), {"panes": (2, 2)}),
            ("window", 4.95, 5.57, 3.6, 4.25, (62, 44, 36), {"panes": (2, 1)}), ("window", 6.9, 7.5, 3.62, 4.27, (62, 44, 36), {"panes": (2, 1)}),
            ("door", 5.5, 6.65, 0.0, 2.45, (132, 76, 56), {"from": "street"}),
        ],
        # The second cut: at this sharp corner the end of the plaster would come out through the stones round the corner.
        cuts=[box(0.5, 0.35, 2.1, 3.78), Polygon([(8.4, -2), (8.7, -2), (8.7, 3.5), (8.55, 3.5), (8.4, 3.5)])],
        draw=_stone_foot, flat=[(0, RAISED, -0.5, 4.23, WALLED, 0.06), (RAISED, 8.6, -0.5, 3.55, WALLED, 0.06), (0.5, 2.1, 0.5, 3.7, (40, 34, 30), 0.1)],
    ),
]


# ---------------------------------------------------------------- Colegio San Francisco de Borja

SAN = "Colegio San Francisco de Borja, "
BORJA = ["Fachada Colegio San Borja, Cusco 04.jpg", "Fuente Colegio San Francisco de Borja 02.jpg", "Colegio Real San Francisco de Borja, Centro Histórico de Cusco.jpg"]
LEFT, MIDDLE = 10.57, 11.56  # lengths of the two walls before the right one


def _at(pixel):
    """Metres along the whole front from a pixel of the photograph taken at the lower pool."""
    return 0.0573 * (pixel - 325) / (1 - 1.05e-4 * pixel)


def _pair(start, *pixels):
    return [(_at(a) - start, _at(b) - start) for a, b in pixels]


def _panels(m, spans):
    """The lower windows are boarded up to the middle."""
    _tone(m, wood=BLUE)
    for a, b in spans:
        for p, q in ((a + 0.05, (a + b) / 2 - 0.03), ((a + b) / 2 + 0.03, b - 0.05)):
            m.box("wood", p, q, 2.75, 3.85, 0.06, 0.1, "k")
            m.box("wood", p + 0.1, q - 0.1, 2.85, 3.75, 0.03, 0.06, "k")


def _sills(m, *spans):
    _tone(m, smooth=GREY)
    for a, b, u in spans:
        m.box("smooth", a - 0.12, b + 0.12, u - 0.16, u, -0.12, 0.05, "k")


UPPER, LOWER = (7.05, 9.2), (2.69, 4.91)
ARCHED = {"arched": True, "frame": "stone", "tone": GREY, "wide": 0.2, "panes": (2, 4)}
_square = {"panes": (4, 4)}
_ua = _pair(0, (365, 383.5), (392, 410.5))
_uw = _pair(0.3, (433, 459.6), (477, 504))  # 0.3 m to the left: the map cuts the wall there
_lw = _pair(0.3, (428, 455), (473, 500))
_ru = _pair(LEFT + MIDDLE, (690, 715), (732, 758), (772.5, 791.5))
_rl = _pair(LEFT + MIDDLE, (688, 714), (731, 756.5), (772.5, 791.5))  # the arched ones 0.7 m to the left: another cut


def _school_left(m, f):
    _tone(m, smooth=GREY, stone=GREY)
    m.slab("stone", box(0, -3.65, 2.35, 8.7).union(box(2.3, 6.8, _ua[1][1] + 0.2, 8.35)).difference(unary_union([arch((a + b) / 2, (b - a) / 2, UPPER[1] + 0.2 - (b - a) / 2, (b - a) / 2, UPPER[0]).buffer(0.1) for a, b in _ua])), -0.07, 0.0, back=False)
    m.box("stone", 0, 1.1, -3.65, 8.7, -0.16, -0.07, "k")
    _sills(m, (_ua[0][0], _ua[1][1], UPPER[0]), (_uw[0][0], _uw[1][1], UPPER[0]), (_lw[0][0], _lw[1][1], LOWER[0]), (2.75, 3.75, LOWER[0]))
    _panels(m, _lw)
    _lamps(m, (5.5, 7.9), (8.07, 4.4))


def _school_right(m, f):
    _sills(m, (_ru[0][0], _ru[1][1], UPPER[0]), (*_ru[2], UPPER[0]), (_rl[0][0], _rl[1][1], LOWER[0]), (*_rl[2], LOWER[0]))
    _panels(m, _rl[:2])
    _lamps(m, (5.3, 7.9), (2.5, 4.4))


GATE = (5.93, 0.95, 0.45, 3.4)  # middle, half width, threshold, spring of the arch


def _arms(m, c, u, w, h, d):
    """A carved tablet with four quarters under a crest, standing on a wall at depth d."""
    m.box("smooth", c - w, c + w, u - h, u + h, d - 0.07, d, "k")
    m.box("smooth", c - w * 1.08, c + w * 1.08, u + h * 0.86, u + h * 1.04, d - 0.13, d, "k")
    before = m.tint
    for i in (-1, 1):
        for j in (-1, 1):
            m.tint = {**before, "smooth": before["smooth"] * (1.35 if i == j else 1.15)}
            t, v = c + i * w * 0.42, u + h * (j * 0.4 - 0.08)
            m.box("smooth", t - w * 0.33, t + w * 0.33, v - h * 0.32, v + h * 0.32, d - 0.11, d - 0.07, "k")
            m.tint = {**before, "smooth": before["smooth"] * 0.75}
            m.box("smooth", t - w * 0.15, t + w * 0.15, v - h * 0.15, v + h * 0.15, d - 0.14, d - 0.11, "k")
    m.tint = before


def _school_portal(m, f):
    c, half, sill, spring = GATE
    _tone(m, smooth=(144, 130, 120), stone=(116, 108, 104))
    hole = arch(c, half, spring, half, sill)
    m.slab("stone", box(c - 2.95, -2.05, c + 2.95, 5.48).difference(arch(c, half, spring, half, -2.05)), -0.16, 0.36, back=False)
    _tone(m, smooth=(98, 90, 86))
    for k in range(3):
        m.box("smooth", c - 1.5 + k * 0.2, c + 1.5 - k * 0.2, -1.75, sill - 0.23 * (2 - k), -0.45 + 0.13 * k, 0.3, "k")
    _tone(m, smooth=(144, 130, 120))
    ring = arch(c, half + 0.28, spring, half + 0.28, sill)
    m.slab("smooth", ring.difference(hole), -0.22, -0.16, back=False)
    m.box("smooth", c - 0.1, c + 0.1, spring + half - 0.02, 4.65, -0.3, -0.16, "k")
    for s in (-1, 1):
        m.box("smooth", *sorted((c + s * half, c + s * (half + 0.32))), spring - 0.12, spring + 0.04, -0.27, 0.1, "k")
        # Pedestal, then two fluted pilasters.
        p, q = sorted((c + s * 1.2, c + s * 2.3))
        m.box("smooth", p - 0.05, q + 0.05, -1.85, 0.7, -0.42, 0.0, "k")
        m.box("smooth", p, q, 0.7, 1.55, -0.38, 0.0, "k")
        for t in (p + 0.08, (p + q) / 2 + 0.04):
            m.box("smooth", t, t + 0.43, 0.8, 1.1, -0.41, -0.38, "k")
            m.box("smooth", t, t + 0.43, 1.17, 1.47, -0.41, -0.38, "k")
        _steps(m, "smooth", p, q, (1.55, 1.7, 0.44))
        for axis in (1.47, 2.03):
            t = c + s * axis
            _steps(m, "smooth", t - 0.21, t + 0.21, (1.7, 1.87, 0.34))
            m.box("smooth", t - 0.21, t + 0.21, 1.87, 4.37, -0.26, 0.0, "k")
            for k in range(5):
                m.box("smooth", t - 0.19 + k * 0.08, t - 0.15 + k * 0.08, 1.95, 4.25, -0.3, -0.26, "kbu")
            _steps(m, "smooth", t - 0.2, t + 0.2, (4.37, 4.49, 0.32), (4.49, 4.63, 0.38))
        m.box("smooth", p - 0.02, q + 0.02, 4.63, 5.17, -0.36, 0.0, "k")
        _rosette(m, (p + q) / 2, 4.92, 0.15, -0.36)
        _steps(m, "smooth", p, q, (5.17, 5.31, 0.46), (5.31, 5.47, 0.56))
        # The raking pieces of the broken pediment.
        rake = Polygon([(c + s * 2.95, 5.47), (c + s * 1.02, 6.6), (c + s * 0.95, 6.83), (c + s * 3.0, 5.7)])
        m.slab("smooth", rake, -0.56, 0.0)
        m.slab("smooth", Polygon([(c + s * 2.85, 5.47), (c + s * 1.05, 5.47), (c + s * 1.05, 6.55)]), -0.2, 0.0)
    m.box("smooth", c - 1.25, c + 1.25, 4.63, 5.17, -0.22, 0.0, "k")
    for k in range(4):
        _rosette(m, c - 0.84 + k * 0.56, 4.92, 0.14, -0.22)
    _steps(m, "smooth", c - 1.2, c + 1.2, (5.17, 5.31, 0.34), (5.31, 5.47, 0.42))
    m.box("stone", c - 1.1, c + 1.1, 5.47, 6.25, -0.12, 0.0, "k")
    _rosette(m, c, 5.85, 0.36, -0.12)
    wall = -0.08  # the bay stands out from the front by this much
    m.box("smooth", c - 0.56, c + 0.56, 6.23, 7.07, wall - 0.06, 0.0, "k")  # the tablet with its wreath
    before = m.tint
    m.tint = {**before, "smooth": before["smooth"] * 1.35}
    wreath = Point(c, 6.65).buffer(0.38, 6)
    m.slab("smooth", wreath.difference(wreath.buffer(-0.11)), wall - 0.09, wall - 0.06, back=False)
    m.tint = before
    _arms(m, c, 8.07, 0.5, 0.62, wall)
    m.slab("smooth", Polygon([(c + r * np.cos(w), 9.15 + r * np.sin(w)) for w, r in zip(np.arange(32) * np.pi / 16, [0.27, 0.21] * 16)]), wall - 0.05, wall, back=False)
    _rosette(m, c, 9.15, 0.17, wall - 0.05)
    # Blue leaves with stepped patterns, and a fan of iron above them.
    _tone(m, wood=(28, 82, 178), metal=(40, 70, 120))
    for k in range(12):  # upright boards
        t, wide = c - half + k * half / 6, half / 6
        m.box("wood", t + 0.004, t + wide - 0.004, sill, spring, 0.2 if k not in (5, 6) else 0.185, 0.26, "bu")
    m.box("wood", c - half, c + half, sill, spring, 0.215, 0.22, "k")
    _tone(m, wood=(20, 62, 146))
    for s in (-1, 1):
        for u, r in ((1.05, 0.2), (1.95, 0.26), (3, 0.22)):
            m.box("wood", c + s * 0.48 - r, c + s * 0.48 + r, u - r, u + r, 0.16, 0.2, "k")
            m.box("wood", c + s * 0.48 - r * 0.5, c + s * 0.48 + r * 0.5, u - r * 0.5, u + r * 0.5, 0.13, 0.16, "k")
    m.slab("glass", arch(c, half, spring, half, spring), 0.3, 0.31, back=False)
    m.box("wood", c - half, c + half, spring - 0.05, spring + 0.05, 0.14, 0.24, "k")
    for w in np.linspace(0.1, 0.9, 9) * np.pi:
        ray, side = np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)]) * 0.014
        p, q = np.array([c, spring]) + ray * 0.25, np.array([c, spring]) + ray * half
        m.slab("metal", Polygon([p - side, q - side, q + side, p + side]), 0.18, 0.2, back=False)
    for r in (0.25, 0.66):
        m.slab("metal", arch(c, r, spring, r, spring).difference(arch(c, r - 0.03, spring, r - 0.03, spring - 0.1)), 0.17, 0.2, back=False)
    _sills(m, *((*w, 7.65) for w in _school_small))


_school_small = _pair(LEFT, (568, 584.6), (611.5, 628.5))
_row = lambda kind, spans, levels, look: [(kind, a, b, *levels, BLUE, look) for a, b in spans]
_c = GATE[0]
_school = {"wall": YELLOW, "joinery": BLUE, "datum": SCHOOL_ZERO, "eaves": {"reach": 0.9, "pitch": 0.3, "boards": (226, 218, 200), "beams": (150, 112, 74)}}
EAVE, FOOT = 10.35, 1.65  # of the school: wall top, and top of its masonry foot
SCHOOL = [
    _front(
        SAN + "left", BORJA, ((2.4, 75.5), (12.1, 79.7)), EAVE, **_school, high=0,
        openings=_row("window", _ua, (UPPER[0], UPPER[1] + 0.2), ARCHED) + _row("window", _uw, UPPER, _square) + _row("window", _lw, LOWER, _square) + _row("window", [(2.75, 3.75)], (LOWER[0], 5.05), ARCHED),
        bands=[(0, LEFT, -1.5, FOOT, 0.06, "stone", GREY)],
        draw=_school_left,
        flat=[(0, 2.35, -1.5, 8.7, GREY, 0.07)],
    ),
    _front(
        SAN + "middle", BORJA, ((12.1, 79.7), (22.7, 84.3)), EAVE, **_school, high=0,
        openings=_row("window", _school_small, (7.65, 9.2), {"panes": (2, 3)}),
        bands=[(0, MIDDLE, -1.5, FOOT, 0.06, "stone", GREY), (_c - 3.15, _c + 3.15, FOOT, EAVE - 0.03, 0.08, "plaster", None)],
        cuts=[arch(_c, GATE[1] + 0.1, GATE[3], GATE[1] + 0.1, -2.05)],
        draw=_school_portal,
        flat=[(_c - 2.95, _c + 2.95, -0.75, 5.45, (118, 108, 102), 0.16), (_c - 2, _c + 2, 5.45, 6.15, (118, 108, 102), 0.16), (_c - 0.95, _c + 0.95, 0.35, 4.05, (28, 82, 178), 0.2), (_c - 0.5, _c + 0.5, 6.25, 8.65, (118, 108, 102), 0.12)],
    ),
    _front(
        SAN + "right", BORJA, ((22.7, 84.3), (32.8, 88.6)), EAVE, **_school, high=0,
        openings=_row("window", _ru[:2], UPPER, _square) + _row("window", _rl[:2], LOWER, _square) + _row("window", _ru[2:], (UPPER[0], UPPER[1] + 0.2), ARCHED) + _row("window", _rl[2:], (LOWER[0], 5.05), ARCHED),
        bands=[(0, 10.98, -1.5, FOOT, 0.06, "stone", GREY), (9.85, 10.98, FOOT, EAVE - 0.03, 0.08, "plaster", None)],
        draw=_school_right,
    ),
]
_slim = {"panes": (2, 4)}
_dark = (52, 60, 84)


def _slender(start, end, *levels):
    """The windows along Calle Ataúd: two rows, in groups of three, all the way up the street. Metres from the front's corner."""
    centres = [15.3 + 10.0 * group + 2.7 * k for group in range(4) for k in range(3)]
    return [("window", t - start - 0.4, t - start + 0.4, u0, u1, _dark, _slim) for t in centres if start < t < end for u0, u1 in levels]


def _corner_eave(m, f):
    """Closes the eave over the sharp corner of the facade, where the two edges end short of each other."""
    tip, edge = [0.0, f.top, 0.0], f.top - 0.9 * 0.3
    p, q = [-1.47, edge, -0.05], [-1.08, edge, -0.9]
    for material, up, lift, colour in (("wood", -1, -0.03, linear(226, 218, 200) / WOOD), ("roof", 1, 0.05, np.full(3, 0.8))):
        corners = [[t, u + lift, d] for t, u, d in (tip, p, q, q)]
        m.quad(material, corners, [0, up, 0], [[t, d] for t, _, d in corners], colour)


# The masonry foot climbs in steps until the street reaches its top. On the map the street climbs past the lower row as well: there it is left out.
_two = ((3.45, 5.75), (7.2, 9.3))
_side = {**_school, "base": "stone", "base_tone": GREY}
SCHOOL += [
    _front(SAN + "side, corner", BORJA, ((32.8, 88.6), (31.3, 89.3)), EAVE, **_side, high=FOOT - 0.1, draw=_corner_eave),
    _front(SAN + "side 1", BORJA, ((31.3, 89.3), (27.9, 96.0)), EAVE, [("window", 2.4, 2.75, 2.7, 3.45, _dark, {"panes": (1, 2)})], **_side, high=1.7),
    _front(SAN + "side, link", BORJA, ((27.9, 96.0), (26.1, 99.6)), EAVE, [("window", 1.0, 1.8, 5.5, 7.4, _dark, _slim)], **_side, high=1.5),
    _front(SAN + "side 2", BORJA, ((26.1, 99.6), (22.2, 106.8)), EAVE, _slender(13.2, 21.4, *_two), **_side, high=1.0),
    _front(SAN + "side 3", BORJA, ((22.2, 106.8), (5.8, 137.8)), EAVE, _slender(21.4, 26.8, *_two) + [w for w in _slender(21.4, 56.4, _two[1]) if w[1] > 26.8 - 21.4], **_side, high=0.3),
]


# ---------------------------------------------------------------- Calle Purgatorio and Córdoba del Tucumán

PURGATORIO = ["Calles del Centro Histórico, Cusco 2026 09.jpg", "Calle Purgatorio, Centro Histórico del Cusco.jpg"]
TUCUMAN = ["Calle Córdoba del Tucumán.jpg"]
TUCUMAN_DUSK = ["Strato Córdoba del Tucumán (Kusko) 01.jpg"]
CLAD = (106, 88, 80)


WHITISH = (222, 218, 208)
PLAIN = {"eaves": {"boards": WHITISH, "beams": (196, 190, 178)}}
TIMBER = {"eaves": {"boards": (168, 104, 58), "beams": (24, 74, 56)}}  # reddish boards on green rafters


def _walled_door(m, f):
    """An old doorway, walled up: its tall jamb stones still stand in the plaster, over a foot of Inca stones."""
    _tone(m, smooth=(104, 90, 82))
    for t0, tall in ((20.1, 2.45), (22.45, 2.75)):
        m.box("stone", t0 + 0.01, t0 + 0.34, f.street(t0) - 0.3, f.street(t0) + tall - 0.03, -0.07, 0.0, "k")
        for k, wide in enumerate((0.36, 0.42, 0.34, 0.4, 0.36)):
            u = f.street(t0) - 0.3 + k * (tall + 0.3) / 5
            m.box("smooth", t0, t0 + wide, u, u + (tall + 0.3) / 5 - 0.012, -0.1, 0.0, "k")
    foot = f.street(21.4)
    m.tint["plaster"] = np.array([0.93, 0.88, 0.78])
    m.slab("plaster", Polygon([(20.47, foot + 1.15), (22.45, foot + 1.05), (22.45, foot + 2.62), (20.47, foot + 2.36)]), -0.012, 0.0, back=False)
    _corner_stones(m, f.street(24.2), 24.59, -1, (1.15, 0.85, 1.05))


def _corner_stones(m, foot, t, way, lengths):
    """Three big Inca blocks at a corner."""
    _tone(m, smooth=(104, 90, 82))
    for k, (length, u0, u1) in enumerate(zip(lengths, (-0.4, 0.63, 1.15), (0.62, 1.15, 1.6))):
        m.box("smooth", *sorted((t, t + way * length)), foot + u0, foot + u1, -0.12, 0.0, "k")


def _white_corner(m, f):
    _corner_stones(m, f.street(0.3), -0.12, 1, (1.5, 1.8, 0.95))


CORNER = 3.15  # top of the cladding, level with the one beside the glass door


def _clad_corner(m, f):
    """Slabs of andesite climbing in steps to the corner, and further up the lane a bay on stepped corbels."""
    m.tint.update(poly=linear(*CLAD) / linear(128, 112, 100))
    m.slab("poly", Polygon([(-0.09, -1.2), (5.2, -0.6), (5.2, 2.35), (4.0, 2.35), (4.0, CORNER), (-0.09, CORNER)]), -0.09, 0.0, back=False)
    a, b, low = 12.4, 15.3, f.street(13.8) + 3.1
    m.tint["plaster"] = m.tint.get("plaster", linear(238, 224, 190) / linear(226, 220, 206))
    m.box("plaster", a, b, low, f.top - 0.25, -0.5, 0.0, "k")
    for k in range(3):
        m.box("plaster", a + 0.1, b - 0.1, low - 0.25 * (k + 1), low - 0.25 * k, -0.38 + 0.12 * k, 0.0, "k")


GLASS_DOOR = (6.7, 9.75, 0.2, 3.5, 4.0, 6.1)  # from, to, threshold, top of the frame, top of the recess right and left
_a, _b, _u, _v, _right, _left = GLASS_DOOR
RECESS = Polygon([(_a, _u), (_b, _u), (_b, _right), (_a, _left)])


def _glass_door(m, f):
    """The wide green glass door beside that corner, set back under a sloping boarded ceiling; the cladding climbs to it in steps."""
    a, b, u, top, right, left = GLASS_DOOR
    clad = Polygon([(0.3, -1.4), (0.3, f.street(0.3) + 2.35), (1.7, f.street(1.7) + 2.35), (1.7, f.street(1.7) + 4.0), (3.2, f.street(3.2) + 4.0), (3.2, 5.9), (3.7, left), (a, left), (b, right), (10.69, right), (10.69, -1.4)])
    m.tint.update(poly=linear(*CLAD) / linear(128, 112, 100))
    m.slab("poly", clad.difference(RECESS), -0.09, 0.0, back=False)
    m.box("smooth", a - 0.05, b + 0.05, u - 0.8, u, -0.12, 0.6, "k")
    # The recess: cheeks, the wall over the door, a cream beam along the slope and the boarded ceiling.
    m.tint["plaster"] = linear(232, 206, 150) / linear(226, 220, 206)
    m.slab("plaster", RECESS.buffer(0.05, join_style="mitre").difference(RECESS), 0.0, 0.62, back=False)
    m.slab("plaster", RECESS.intersection(box(a, top, b, 9)), 0.4, 0.62, back=False)
    m.slab("plaster", Polygon([(a - 0.05, left), (b + 0.05, right), (b + 0.05, right + 0.32), (a - 0.05, left + 0.32)]), -0.12, 0.05)
    m.tint["wood"] = linear(128, 66, 36) / WOOD
    m.quad("wood", [[a, left - 0.02, 0], [b, right - 0.02, 0], [b, right - 0.02, 0.4], [a, left - 0.02, 0.4]], [0, -1, 0], [[0, 0], [3.7, 0], [3.7, 0.4], [0, 0.4]])
    _tone(m, wood=(20, 74, 54))
    m.box("glass", a, b, u, top, 0.52, 0.53, "k")
    for k in range(5):
        t = a + k * (b - a) / 4
        m.box("wood", max(t - 0.05, a), min(t + 0.05, b), u, top if k % 2 == 0 else u + 2.3, 0.42, 0.52, "k")
    for v in (0.06, 1.15, 2.3, 2.85, top - u - 0.06):
        m.box("wood", a, b, u + v - 0.06, u + v + 0.06, 0.41, 0.52, "k")
    m.tint["plaster"] = np.array([0.38, 0.5, 0.49])
    for k in range(4):
        t = a + k * (b - a) / 4
        for v, w in ((0.14, 1.07), (1.5, 2.22)):
            m.box("plaster", t + 0.08, t + (b - a) / 4 - 0.08, u + v, u + w, 0.49, 0.52, "k")


_street = {"from": "street"}
_trim = {"frame": "wood", "wide": 0.07}  # also hides the joint between a doorway and the masonry beside it
_sash = {"rail": "wood", "reach": 0.12, "side": 0.06, "high": 0.9, "panes": (2, 5), **_street}
_balcony = {"rail": "iron", "reach": 0.4, "panes": (2, 4), **_street}
BLACK = (34, 36, 36)
LANES = [
    _front(
        "Calle Purgatorio, white wall", PURGATORIO, ((103.3, 119.2), (114.8, 97.6)), 6.0, wall=WHITE, joinery=BLACK, base="inca", high=1.1, base_tone=(108, 92, 84),
        openings=[("grille", 8.75, 9.65, 3.7, 5.3, BLACK, _street), ("window", 3.1, 3.9, 3.5, 4.8, BLACK, _street)],
        **PLAIN, draw=_walled_door, flat=[(20.1, 20.5, -0.6, 2.4, (104, 90, 82), 0.09), (22.45, 22.85, -0.8, 2.4, (104, 90, 82), 0.09)],
    ),
    _front(
        "Calle Purgatorio, clad corner", PURGATORIO, ((113.2, 96.8), (105.9, 110.3)), 7.4, wall=(238, 224, 190), joinery=GREEN, base="rubble", high=1.4,
        openings=[("window", 7.6, 9.2, 3.0, 4.6, GREEN, {"panes": (2, 1), **_street})],
        **TIMBER, draw=_clad_corner, flat=[(0, 4.0, -0.8, CORNER, CLAD, 0.09), (4.0, 5.2, -0.4, 2.35, CLAD, 0.09), (12.4, 15.3, 3.2, 7.1, (232, 218, 184), 0.5)],
    ),
    _front(  # the roof over it is estimated with the rest of that long wall
        "Córdoba del Tucumán, glass door", PURGATORIO + TUCUMAN_DUSK, ((103.89, 91.72), (113.2, 96.8)), None, **TIMBER, wall=(238, 224, 190), joinery=GREEN, base="rubble", high=1.2,
        cuts=[RECESS], draw=_glass_door, flat=[(0.3, 1.7, -0.8, 2.3, CLAD, 0.09), (1.7, 3.2, -0.8, 3.9, CLAD, 0.09), (3.2, 6.7, -0.8, 6.0, CLAD, 0.09), (9.75, 10.6, -0.6, 4.0, CLAD, 0.09), (6.7, 9.75, 0.2, 3.5, (70, 100, 90), 0.12), (6.7, 9.75, 3.5, 5.0, (96, 58, 38), 0.12)],
    ),
    _front(  # from one photograph at dusk: a blank wall and one closed bay, whose carving cannot be made out
        "Córdoba del Tucumán, wall with a closed bay", TUCUMAN_DUSK, ((91.59, 84.98), (103.89, 91.72)), None, **TIMBER, wall=(238, 224, 190), joinery=(70, 48, 38), base="rubble", high=1.0,
        balconies=[(2.1, 4.3, 3.45, 8.15, "closed", (70, 48, 38))],
    ),
    _front(
        "Córdoba del Tucumán, yellow house", TUCUMAN, ((141.6, 107.9), (111.6, 92.2)), 7.0, wall=(236, 222, 178), joinery=GREEN, base="rubble", base_tone=(112, 102, 92), high=1.25,
        openings=[
            ("french", 3.7, 5.0, 4.15, 6.4, BLACK, _sash), ("french", 8.9, 10.0, 3.8, 5.9, BLACK, _sash), ("french", 13.9, 15.0, 3.8, 5.9, BLACK, _sash),
            *(("french", t, t + 1.05, 3.8, 5.9, (26, 60, 46), _balcony) for t in (20.1, 23.9, 27.4)),
            ("shutter", 3.65, 4.95, 1.45, 2.95, (70, 74, 46), _street),
            ("door", 9.35, 10.5, 0, 2.55, BLACK, {**_street, "frame": "stone", "tone": (112, 96, 86), "wide": 0.22}), ("open", 14.6, 15.7, 0, 2.5, BLACK, {**_street, **_trim}), ("door", 20.1, 21.2, 0, 2.5, BLACK, {**_street, **_trim}),
        ],
        **PLAIN,
    ),
    _front(
        "Córdoba del Tucumán, white wall", TUCUMAN, ((114.8, 97.6), (138.3, 110.1)), 6.6, wall=WHITE, joinery=BLACK, base="inca", high=1.15, base_tone=(104, 88, 80), **PLAIN, draw=_white_corner,
        openings=[("window", 21.8, 22.7, 4.0, 5.9, BLACK, _street), ("window", 19.1, 19.9, 1.95, 3.1, BLACK, _street), ("window", 13.2, 14.0, 1.95, 3.1, BLACK, _street)],
    ),
]


# Missing on the map (data/houses.json). Seen at dusk and very obliquely: two low openings, dark ones above, crumbling plaster.
LANES.append(_front(
    "Córdoba del Tucumán, adobe house", TUCUMAN_DUSK, ((111.4, 92.0), (93.9, 81.4)), 5.6, wall=(206, 176, 136), joinery=(52, 40, 34), base="rubble", high=0.5, base_tone=(118, 104, 92),
    openings=[
        ("shutter", 2.6, 3.6, 1.2, 2.3, (52, 40, 34), _street), ("door", 6.6, 7.7, 0, 2.1, (52, 40, 34), {**_street, **_trim}), ("door", 14.0, 15.1, 0, 2.2, (52, 40, 34), {**_street, **_trim}),
        *(("shutter", t, t + 0.95, 3.4, 4.9, (44, 34, 30), _street) for t in (4.4, 8.2, 12.0, 15.8)),
    ],
    eaves={"boards": (110, 84, 64), "beams": (74, 54, 42)},
))


# ---------------------------------------------------------------- Cuesta del Almirante, the low house on the left

COFFEE = (124, 72, 42)
ALMIRANTE = ["Cuesta del Almirante - memoria colonial, Centro Histórico de Cusco.jpg"]
_low = {"base": "smooth", "high": 0.9, "base_tone": (112, 98, 90), "joinery": COFFEE, "datum": HOUSE_ZERO, "eaves": {"reach": 0.95, "pitch": 0.3, "boards": WHITISH, "beams": None}}
_bars = {"panes": (2, 5), "frame": None}
PORTAL = (4.85, 6.65, 0.12, 2.62)


def _block_portal(m, f):
    """Two panelled leaves in a frame of big rusticated blocks."""
    _tone(m, smooth=(104, 92, 86), wood=COFFEE)
    a, b, sill, top = PORTAL
    m.slab("smooth", box(a - 0.42, -1.2, b + 0.42, top + 0.5).difference(box(a, sill, b, top)), -0.06, 0.3, back=False)
    for u in np.arange(sill, top - 0.2, (top - sill) / 5):
        for t in (a - 0.38, b + 0.03):
            m.box("smooth", t, t + 0.35, u + 0.03, u + (top - sill) / 5 - 0.03, -0.11, -0.06, "k")
    for t in np.linspace(a - 0.38, b + 0.38, 6)[:-1]:
        m.box("smooth", t + 0.02, t + (b - a + 0.76) / 5 - 0.02, top + 0.05, top + 0.46, -0.11, -0.06, "k")
    m.box("smooth", a - 0.1, b + 0.1, -1.2, sill, -0.15, 0.3, "k")
    m.box("smooth", a - 0.4, b - 0.4, -1.2, sill - 0.2, -0.42, 0.0, "k")  # a step down to the steep pavement
    m.box("wood", a, b, sill, top, 0.22, 0.26, "k")
    for i in range(2):
        for j in range(7):
            w, h = (b - a) / 2, (top - sill) / 7
            m.box("wood", a + i * w + 0.1, a + (i + 1) * w - 0.1, sill + j * h + 0.06, sill + (j + 1) * h - 0.06, 0.17, 0.22, "k")
    m.box("smooth", (a + b) / 2 - 0.09, (a + b) / 2 + 0.09, sill, top, 0.1, 0.26, "k")


HOUSE = [
    _front("Cuesta del Almirante, lower end", ALMIRANTE, ((33.3, 26.5), (34.5, 28.3)), None, wall=(230, 212, 176), **_low),
    _front(
        "Cuesta del Almirante, stone portal", ALMIRANTE, ((34.5, 28.3), (38.5, 34.3)), 4.55, wall=(230, 212, 176), **_low,
        openings=[("window", 0.6, 1.85, 2.95, 4.2, COFFEE, {"panes": (3, 3)}), ("window", 3.1, 3.8, 2.9, 4.25, COFFEE, {"panes": (1, 3)})],
        bands=[(0, PORTAL[0] - 0.42, -0.5, 1.5, 0.015, "plaster", (228, 224, 216))],
        cuts=[box(PORTAL[0] - 0.1, -1.5, PORTAL[1] + 0.1, PORTAL[3] + 0.1)],
        draw=_block_portal, flat=[(4.43, 7.07, -0.4, 3.12, (104, 92, 86), 0.08), (*PORTAL, COFFEE, 0.12)],
    ),
    _front(
        "Cuesta del Almirante, grilles", ALMIRANTE, ((38.5, 34.3), (43.1, 41.2)), 4.55, wall=WHITE, **_low,
        openings=[("grille", 0.6, 1.75, 2.35, 4.2, COFFEE, _bars), ("grille", 3.35, 4.4, 2.3, 4.1, COFFEE, _bars), ("door", 4.8, 5.65, 0.05, 2.45, COFFEE, {**_trim, "from": "street"}), ("door", 6.4, 7.25, 0.05, 2.4, COFFEE, {**_trim, "from": "street"})],
    ),
    # On the map the long roof beside the pools belongs to this end, so it cannot come down quite as far as in the photograph.
    # Two photographs were taken standing on paving where the map draws this house: beside the pools its roof lies about level with them.
    _front("Roof beside the pools", BORJA[1:2] + INKA[2:3], ((46.3, 45.9), (12.9, 70.1)), None, wall=(200, 188, 172), high=0, datum=HOUSE_ZERO, eaves=None, bands=[(0, 41.3, -3, 4.94, 0.04, "rubble", None)]),
    _front("Cuesta del Almirante, corner", ALMIRANTE, ((43.1, 41.2), (46.3, 45.9)), 4.95, wall=WHITE, **_low, openings=[("grille", 0.3, 1.35, 2.6, 3.85, COFFEE, _bars)]),
]


# ---------------------------------------------------------------- Cuesta del Almirante, the right side

NAVY = (46, 62, 108)
SLATE = (96, 104, 116)
RUST = (150, 128, 108)


def _vault_edge(m, f):
    """The chapel's stone roof ends in a dark slab over the rubble wall."""
    size = 1.9  # smaller stones than elsewhere
    corners = [(0, f.street(0) - 0.4), (f.length, f.street(f.length) - 0.4), (f.length, f.top - 0.2), (0, f.top - 0.2)]
    m.tint["rubble"] = linear(*RUST) / linear(134, 120, 104)
    m.quad("rubble", [[t, u, -0.07] for t, u in corners], [0, 0, -1], [[t * size, u * size] for t, u in corners])
    _tone(m, smooth=(78, 68, 62))
    _steps(m, "smooth", 0, f.length, (f.top - 0.36, f.top - 0.2, 0.16), (f.top - 0.2, f.top, 0.32))


def _cage(m, a, b, u0, u1, reach=0.22):
    """A black window grille standing out from the wall."""
    before = m.tint
    m.tint = {**before, "metal": linear(26, 28, 34) / linear(235, 235, 235)}
    for t in np.linspace(a, b, 9):
        m.box("metal", t - 0.01, t + 0.01, u0, u1, -reach, -reach + 0.02, "blr")
    for u in np.linspace(u0, u1, 6):
        m.box("metal", a, b, u - 0.01, u + 0.01, -reach - 0.005, -reach + 0.015, "bu")
        for t in (a, b):
            m.box("metal", t - 0.01, t + 0.01, u - 0.01, u + 0.01, -reach, 0.0, "f")
    for t in (a, b):
        m.box("metal", t - 0.01, t + 0.01, u0, u1, -reach / 2 - 0.01, -reach / 2 + 0.01, "b")
    m.tint = before


def _stepped_foot(start, cages, sills=()):
    """The painted foot comes down the hill in steps, and grilles stand before the windows."""

    def draw(m, f):
        m.tint["plaster"] = linear(*SLATE) / linear(226, 220, 206)
        edges = np.linspace(start, f.length, max(1, round((f.length - start) / 2.2)) + 1)
        for a, b in zip(edges, edges[1:]):
            m.slab("plaster", box(a, f.street(b) - 0.5, b, f.street(a) + 0.85), -0.07, 0.0, back=False)
        for window in cages:
            _cage(m, *window)
        for a, b, u in sills:
            m.box("smooth", a - 0.05, b + 0.05, u - 0.08, u, -0.08, 0.2, "k")

    return draw


_hotel = {"wall": (232, 226, 212), "joinery": NAVY, "datum": MUSEUM_ZERO, "eaves": {"reach": 1.1, "pitch": 0.25, "boards": (226, 220, 206), "beams": (86, 46, 36), "gap": 0.45}}
_painted = {"base": "smooth", "base_tone": SLATE}
_blue = {"panes": (2, 4)}
_low_grille = lambda a: ("grille", a, a + 1.15, 1.3, 2.95, (40, 44, 56), {"panes": (2, 3), "from": "street"})
OPPOSITE = [
    _front("Capilla del Santísimo, wall on the Cuesta", ALMIRANTE, ((43.2, 34.0), (39.1, 28.0)), 1.0, wall=RUST, base="rubble", base_tone=RUST, high=2.0, datum=MUSEUM_ZERO, eaves=None, bands=[(0, 7.3, -4.5, 0.98, 0.06, "rubble", RUST)], draw=_vault_edge, flat=[(0, 7.27, 0.65, 1.0, (78, 68, 62), 0.3)]),
    _front(
        "Cuesta del Almirante, white house, lower end", ALMIRANTE, ((46.6, 38.6), (43.2, 34.0)), 4.5, **_hotel, **_painted, high=0.7,
        openings=[("window", 0.6, 1.8, 2.3, 4.0, NAVY, _blue), ("window", 4.2, 5.4, 2.3, 4.0, NAVY, _blue), _low_grille(1.8)],
        draw=_stepped_foot(0.0, [(0.5, 1.9, 2.15, 4.05), (4.1, 5.5, 2.15, 4.05)]),
    ),
    _front(
        "Cuesta del Almirante, white house, middle", ALMIRANTE, ((49.8, 43.3), (46.6, 38.6)), 4.5, **_hotel, **_painted, high=0.7,
        openings=[("window", 2.2, 3.4, 2.3, 4.0, NAVY, _blue), _low_grille(1.3)],
        draw=_stepped_foot(0.0, [(2.1, 3.5, 2.15, 4.05)]),
    ),
    _front(
        "Cuesta del Almirante, white house, upper end", [INKA[2], *ALMIRANTE], ((56.5, 54.0), (49.8, 43.3)), 4.5, **_hotel, base="rubble", high=0.45,
        openings=[
            ("door", 0.3, 1.6, 0.05, 2.1, (186, 132, 66), {"from": "street"}), ("grille", 0.35, 1.25, 2.4, 3.95, (62, 40, 32), {"panes": (3, 3)}),
            ("grille", 2.1, 2.85, 0.2, 1.05, (40, 36, 34), {"panes": (2, 1)}), ("grille", 3.8, 4.65, 0.15, 1.05, (40, 36, 34), {"panes": (2, 1)}), _low_grille(6.6), _low_grille(10.0),
        ],
        draw=_stepped_foot(6.0, [], [(2.1, 2.85, 0.2), (3.8, 4.65, 0.15)]), flat=[(6.0, 12.6, -1.8, 0.1, SLATE, 0.06)],
    ),
]

FRONTS = MUSEUM + CASONA + SCHOOL + LANES + HOUSE + OPPOSITE
