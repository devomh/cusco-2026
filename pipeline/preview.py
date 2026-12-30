"""Look at some houses without a whole build: redraws the tiles they stand in and photographs them in the browser.

    uv run python pipeline/preview.py OUT VIEW [VIEW ...]     pictures go to OUT/<name>.png
    uv run python pipeline/preview.py --map X N [RADIUS]      lists the walls around a place, to read off a front's ends
    uv run python pipeline/preview.py --list [MODULE]         says which mapped walls each front was found on

VIEW is name=x,n,to_x,to_n[,pitch[,fov[,photo.jpg]]]: stand at x, n and look towards to_x, to_n (local metres);
pitch is positive downwards. With a
photo, OUT/<name>.jpg shows photo and model side by side. Needs one whole build first (houses.pickle, web/dist).
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import chapels
import city
import terrace
from build import MODELS, ROOT, height_at


def load():
    data = pickle.loads((MODELS / "houses.pickle").read_bytes())
    raised = terrace.Raised()
    return data, lambda x, n: raised.height(x, n, height_at(data["grid"], x, n)), city.Streets(data["streets"], data["solids"])


def walls_near(x, n, radius):
    data, height, named = load()
    print("walls facing open ground: left end -> right end as seen from outside, length, eave above the street, building")
    for number, piece, top, more in data["jobs"]:
        if piece.distance(city.Point(x, n)) > radius or "flat" in more:
            continue
        for w in city.describe(number, piece, top, data["built"], named, height, **more)["walls"]:
            b = w["a"] + w["along"] * w["length"]
            line = city.shapely.LineString([w["a"], b])
            if w["kind"] == "street" and line.distance(city.Point(x, n)) <= radius:
                street = named.tree.nearest(line.interpolate(0.5, normalized=True))
                front = f"  <- {w['front']['name']}" if w["front"] else ""
                print(f"({w['a'][0]:.1f}, {w['a'][1]:.1f}) -> ({b[0]:.1f}, {b[1]:.1f})  {w['length']:5.1f} m  eave {top - w['ground'].mean():4.1f}  street {w['ground'][0]:.1f}..{w['ground'][-1]:.1f}  building {number}  on {named.streets[street]['name']}{front}")


def matched(module):
    data, height, named = load()
    found = {f["name"]: [] for f in city.fronts.FRONTS if module in (None, f["module"])}
    for number, piece, top, more in data["jobs"]:
        b = city.describe(number, piece, top, data["built"], named, height, **more)
        for w in b["walls"]:
            if w["front"] and w["front"]["name"] in found:
                found[w["front"]["name"]].append(f"{w['shift']:.1f}..{w['shift'] + w['length']:.1f} m on building {number}, eave {b['top'] - w['front']['ref']:.1f}, {len(w['holes'])} openings")
    for name, walls in found.items():
        wanted = len(next(f for f in city.fronts.FRONTS if f["name"] == name).get("openings", ()))
        print(f"{name} ({wanted} openings):", "; ".join(walls) or "NOT FOUND ON ANY WALL")


def main():
    if sys.argv[1] == "--list":
        return matched(sys.argv[2] if len(sys.argv) > 2 else None)
    if sys.argv[1] == "--map":
        return walls_near(*map(float, sys.argv[2:4]), float(sys.argv[4]) if len(sys.argv) > 4 else 25)
    out = Path(sys.argv[1]).resolve()
    (out / "near").mkdir(parents=True, exist_ok=True)
    views = {}
    for view in sys.argv[2:]:
        name, rest = view.split("=", 1)
        v = rest.split(",")
        views[name] = ([float(q) for q in v[:4]], float(v[4]) if len(v) > 4 and v[4] else -0.05, float(v[5]) if len(v) > 5 and v[5] else 1.0, v[6] if len(v) > 6 else None)
    data, height, named = load()
    # Every tile with a real front, or in front of a camera, is drawn afresh.
    spots = city.shapely.union_all([city.shapely.LineString(np.array(v[0]).reshape(2, 2)).buffer(22) for v in views.values()])
    tiles = {city.tile_of(job[1]) for job in data["jobs"] if job[1].intersects(spots)}
    jobs = {}
    for number, piece, top, more in data["jobs"]:
        if (key := city.tile_of(piece)) in tiles:
            jobs.setdefault(key, []).append(city.describe(number, piece, top, data["built"], named, height, **more))
            chapels.correct(jobs[key][-1:])
    for old in (out / "near").glob("*.glb"):
        old.unlink()
    tool = ROOT / "web/node_modules/.bin/gltf-transform"
    running = []
    for key, buildings in jobs.items():
        raw = out / "near" / f"{key}.raw"
        _, tile, faces, _ = city.detail((key, buildings))
        print(f"tile {key}: {faces} triangles")
        raw.write_bytes(tile)
        raw = raw.rename(raw.with_name(f"{key}_raw.glb"))
        running.append((raw, subprocess.Popen([tool, "meshopt", raw, raw.with_name(f"{key}.glb"), "--level", "medium"], stdout=subprocess.DEVNULL)))
    for raw, process in running:
        assert process.wait() == 0
        raw.unlink()
    lines = []
    for name, ((x, n, a, b), pitch, fov, _) in views.items():
        lines.append(f"{name}={x},{n},{np.arctan2(a - x, b - n)},{pitch},{fov}")
    subprocess.run(["flock", "/tmp/cusco-preview.lock", "node", ROOT / "web/scripts/look.ts", out, *lines], check=True, cwd=ROOT / "web")
    for name, view in views.items():
        if view[3]:
            shot, photo = Image.open(out / f"{name}.png").convert("RGB"), Image.open(view[3]).convert("RGB")
            photo.thumbnail((1000, 750))
            shot.thumbnail((1000, 750))
            sheet = Image.new("RGB", (photo.width + shot.width, max(photo.height, shot.height)))
            sheet.paste(photo, (0, 0))
            sheet.paste(shot, (photo.width, 0))
            sheet.save(out / f"{name}.jpg", quality=88)
    print("drew", ", ".join(sorted(jobs)), "->", out)


if __name__ == "__main__":
    main()
