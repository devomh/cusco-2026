"""Real house fronts, drawn by eye from openly licensed photographs, in place of the invented ones.

Each module of this package holds a list FRONTS. A front is a dict about one stretch of street wall:

  name, photos    what it is, and the titles of the Commons photographs it was read off
  line            ((x, n), (x, n)): its two ends in local metres, LEFT to RIGHT as seen from the street. It is matched
                  to the mapped walls that run along it within 1.6 m, so read the ends off the building's outline.
  eave            height of the eaves above the street (at the middle of the front); omit to keep the estimate
  eaves           None: no roof edge here (a parapet, a gable, a portal that rises through it). Or a dict: reach (0.62 m over
                  the street), pitch (0.42), boards (colour of the underside), beams (colour of the rafters, None: none), gap
  datum           (x, n, up): count heights from up metres above the street at this point, not from the street at the middle
                  of the front. Fronts of one building that share a datum keep their storeys level whatever the ground does
  wall, joinery   plaster colour (r, g, b as in the photo's sunlit wall), and a name from arcade.TINTS or a colour
  base, high      masonry at the foot (inca, poly, rubble, smooth, stone) and how far up it goes; high 0: none
  base_tone       its colour, if the usual one is wrong
  openings        list of (kind, t, width, bottom, top[, joinery[, look]]): t is the middle, in metres from the left end
                  kinds: window, french (window with a small balcony), grille, shutter, shop, door, gate, open (dark way in)
                  Doors, gates, shops and open ways count bottom and top from the street in front of them; windows and
                  french windows from the street at the middle of the front (look {"from": "street"} or "ref" to change).
                  look: arched True or a rise in metres; frame "stone", "wood", "plaster" or None; tone the frame's
                  colour; wide the frame's width; panes (columns, rows); rail "wood" or "iron" and reach for french;
                  studs True for iron studs on a gate; inside 0-3 picks a shop interior; louvres True for shutters
  balconies       list of (t0, t1, floor, top, style[, joinery]); styles as in arcade.balcony
  bands           list of (t0, t1, bottom, top, depth, material, colour or None): cornices, sills, painted plinths
  cuts            shapes (t, u) cut out of the wall, for things made by draw
  draw            function(m, f): anything else, up close only. t runs from the left end, u is measured from the street
                  at the middle of the front, d goes into the wall (negative: towards the street). f.length, f.top,
                  f.street(t) say how long and high the wall is and where the street lies.
  flat            list of (t0, t1, bottom, top, colour[, gap]): what draw should look like from far away
"""
import importlib
import pkgutil

import numpy as np

KEYS = {"name", "photos", "line", "eave", "eaves", "datum", "wall", "joinery", "base", "high", "base_tone", "openings", "balconies", "bands", "cuts", "draw", "flat"}
FRONTS, DRAW = [], {}  # draw functions are kept apart: descriptions travel between processes
for _module in sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "parts"):
    for _front in importlib.import_module(f"{__name__}.{_module}").FRONTS:
        assert _front.keys() <= KEYS, f"{_front.get('name')}: unknown {_front.keys() - KEYS}"
        assert _front["name"] not in DRAW, f"two fronts are called {_front['name']}"
        DRAW[_front["name"]] = _front.get("draw")
        FRONTS.append({k: v for k, v in _front.items() if k != "draw"} | {"module": _module})


def cut(a, b):
    """Split a wall where real fronts begin and end: [(start, end, front or None, t at its start)]."""
    length = float(np.hypot(*(b - a)))
    along = (b - a) / length
    found = []
    for front in FRONTS:
        p, q = (np.array(v, float) for v in front["line"])
        size = np.hypot(*(q - p))
        way = (q - p) / size
        if along @ way < 0.95:
            continue
        s0, s1 = sorted(((p - a) @ along, (q - a) @ along))
        s0, s1 = max(s0, 0), min(s1, length)
        if s1 - s0 < min(0.8, 0.8 * length):
            continue
        middle = a + along * (s0 + s1) / 2 - p
        if abs(middle @ [way[1], -way[0]]) > 1.6:
            continue
        s0, s1 = 0 if s0 < 0.5 else s0, length if length - s1 < 0.5 else s1
        found.append((s0, s1, front, float((a + along * s0 - p) @ way)))
    found.sort(key=lambda f: f[0])
    out, at = [], 0
    for s0, s1, front, shift in found:
        if s0 < at - 0.5:
            print(f"front {front['name']} overlaps another one: left out here")
            continue
        s0 = max(s0, at)
        if s0 > at:
            out.append((a + along * at, a + along * s0, None, 0))
        out.append((a + along * s0, a + along * s1, front, shift))
        at = s1
    if at < length:
        out.append((a + along * at, b, None, 0))
    return out
