"""Download the raw open data once. Outputs are committed, so builds are reproducible."""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.windows import from_bounds

CONTACT = ("phone", "email", "fax", "website", "contact:")
RAW = Path(__file__).parent.parent / "data" / "raw"
LAT, LON, RADIUS = -13.5163, -71.9787, 520
# Four independent 30 m height models. None sees the streets themselves; averaged, they err half as much as one alone.
BUCKET = "https://opentopography.s3.sdsc.edu/raster"
DEMS = {
    "copernicus": "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S14_00_W072_00_DEM/Copernicus_DSM_COG_10_S14_00_W072_00_DEM.tif",
    "gedtm": "https://s3.opengeohub.org/global/dtm/v1.2/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif",
    "aw3d": f"{BUCKET}/AW3D30/AW3D30_global/ALPSMLC30_S014W072_DSM.tif",
    "nasadem": f"{BUCKET}/NASADEM/NASADEM_be/NASADEM_HGT_s14w072.tif",
}

# 2023 layer. Cusco sits on a UTM zone edge, so this tile is in zone 18S.
HEIGHTS = (
    "https://storage.googleapis.com/open-buildings-temporal-data/v1/geotiffs/"
    "916dc_2023_06_30/tile_6yyv1gePrLU.tif"
)
OVERTURE = "s3://overturemaps-us-west-2/release/2026-12-16.0/theme=buildings/type=building/*"


# Sentinel-2, 4 July 2025, 0.25% cloud: the colours of the hills around the city.
SATELLITE = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/18/L/ZL/2025/7/"
    "S2A_18LZL_20250704_0_L2A/TCI.tif"
)
HILLS = 12000  # metres from the plaza


def fetch_osm():
    around = f"(around:{RADIUS},{LAT},{LON})"
    kinds = ["building", "highway", "leisure", "landuse", "place", "natural", "amenity", "barrier", "historic"]
    body = "".join(f'nwr["{k}"]{around};' for k in kinds)
    query = f"[out:json][timeout:90];({body});out geom;"
    request = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=urllib.parse.urlencode({"data": query}).encode(),
        headers={"User-Agent": "osm-world-builder/0.1"},
    )
    data = json.load(urllib.request.urlopen(request, timeout=120))
    if data.get("remark"):
        raise RuntimeError(data["remark"])
    data["elements"].sort(key=lambda e: (e["type"], e["id"]))
    for e in data["elements"]:  # how to reach the shops is nobody's business here
        if "tags" in e:
            e["tags"] = {k: v for k, v in e["tags"].items() if not k.startswith(CONTACT)}
    (RAW / "osm.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print("osm elements", len(data["elements"]))


def fetch_dem():
    pad, models = 0.008, {}
    for name, url in DEMS.items():
        with rasterio.open(url) as src:
            window = from_bounds(LON - pad, LAT - pad, LON + pad, LAT + pad, src.transform)
            window = window.round_offsets().round_lengths()
            z = src.read(1, window=window).astype(np.float32)
            t = src.window_transform(window)
        # Pixel-centre coordinates.
        models[name] = z
        models[f"{name}_lon"] = t.c + t.a * (np.arange(z.shape[1]) + 0.5)
        models[f"{name}_lat"] = t.f + t.e * (np.arange(z.shape[0]) + 0.5)
        print("heights", name, z.shape, z.min(), z.max())
    np.savez_compressed(RAW / "dems.npz", **models)


def fetch_hills():
    """Terrain (60 m) and satellite colours (12 m) of the surrounding hills, on the local grid."""
    e0, n0 = Transformer.from_crs(4326, 32719, always_xy=True).transform(LON, LAT)

    def sample(url, crs, step, bands):
        axis = np.arange(-HILLS, HILLS + 1, step, dtype=float)
        x, n = np.meshgrid(axis, axis)
        a, b = Transformer.from_crs(32719, crs, always_xy=True).transform(x + e0, n + n0)
        with rasterio.open(url) as src:
            pad = 3 * abs(src.res[0])
            window = from_bounds(a.min() - pad, b.min() - pad, a.max() + pad, b.max() + pad, src.transform)
            window = window.round_offsets().round_lengths()
            data = src.read(bands, window=window, boundless=False)
            t = src.window_transform(window.intersection(rasterio.windows.Window(0, 0, src.width, src.height)))
        row = ((b - t.f) / t.e).astype(int).clip(0, data.shape[1] - 1)
        col = ((a - t.c) / t.a).astype(int).clip(0, data.shape[2] - 1)
        return axis, data[:, row, col]

    axis, z = sample(DEMS["copernicus"], 4326, 60, [1])
    np.savez_compressed(RAW / "hills.npz", axis=axis, z=z[0].astype("f4"))
    _, colour = sample(SATELLITE, 32718, 12, [1, 2, 3])
    Image.fromarray(np.moveaxis(colour, 0, 2)[::-1]).save(RAW / "hills.jpg", quality=90)
    print("hills", z.shape, z.min(), z.max(), colour.shape)


def fetch_heights():
    """Google Open Buildings 2.5D: estimated height and presence, resampled to 1 m around the centre."""
    e0, n0 = Transformer.from_crs(4326, 32719, always_xy=True).transform(LON, LAT)
    axis = np.arange(-490, 490) + 0.5
    x, n = np.meshgrid(axis, axis)
    e18, n18 = Transformer.from_crs(32719, 32718, always_xy=True).transform(x + e0, n + n0)
    with rasterio.open(HEIGHTS) as src:
        window = from_bounds(e18.min() - 2, n18.min() - 2, e18.max() + 2, n18.max() + 2, src.transform)
        window = window.round_offsets().round_lengths()
        data = src.read([2, 3], window=window)
        t = src.window_transform(window)
    row, col = ((n18 - t.f) / t.e).astype(int), ((e18 - t.c) / t.a).astype(int)
    height, presence = data[:, row, col]
    np.savez_compressed(RAW / "heights.npz", axis=axis, height=height.astype("f2"), presence=presence.astype("f2").round(2))
    print("heights", height.shape, "median", np.median(height))


def fetch_extra_footprints():
    """Buildings that OpenStreetMap lacks, from Google and Microsoft via Overture."""
    db = duckdb.connect()
    db.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2'")
    d = 0.0047
    rows = db.execute(f"""
        SELECT id, sources[1].dataset, ST_AsGeoJSON(geometry) FROM read_parquet('{OVERTURE}')
        WHERE bbox.xmin < {LON + d} AND bbox.xmax > {LON - d} AND bbox.ymin < {LAT + d} AND bbox.ymax > {LAT - d}
        AND sources[1].dataset <> 'OpenStreetMap' ORDER BY id""").fetchall()
    out = [{"id": i, "dataset": s, "geometry": json.loads(g)} for i, s, g in rows]
    (RAW / "extra_footprints.json").write_text(json.dumps(out, separators=(",", ":")))
    print("extra footprints", len(out))


def fetch_town():
    """Houses between 300 m and 2.2 km away, reduced to rectangles: east, north, length, width, angle."""
    import shapely
    from shapely.ops import transform

    dlat, dlon = 2200 / 110600, 2200 / 108200
    db = duckdb.connect()
    db.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2'")
    rows = db.execute(f"""SELECT ST_AsWKB(geometry) FROM read_parquet('{OVERTURE}')
        WHERE bbox.xmin BETWEEN {LON - dlon} AND {LON + dlon} AND bbox.ymin BETWEEN {LAT - dlat} AND {LAT + dlat}
        ORDER BY id""").fetchall()
    e0, n0 = Transformer.from_crs(4326, 32719, always_xy=True).transform(LON, LAT)
    to_utm = Transformer.from_crs(4326, 32719, always_xy=True)
    out = []
    for (wkb,) in rows:
        shape = transform(to_utm.transform, shapely.from_wkb(bytes(wkb)))
        x, n = shape.centroid.x - e0, shape.centroid.y - n0
        if shape.area < 25 or not 290 < np.hypot(x, n) < 2200:
            continue
        ring = np.asarray(shapely.minimum_rotated_rectangle(shape).exterior.coords)
        a, b = ring[1] - ring[0], ring[2] - ring[1]
        a, b = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
        fill = np.sqrt(shape.area / (np.hypot(*a) * np.hypot(*b)))  # keep the real floor area
        out.append((x, n, np.hypot(*a) * fill, np.hypot(*b) * fill, np.arctan2(a[1], a[0])))
    np.savez_compressed(RAW / "town.npz", houses=np.array(out, "f4").round(2))
    print("town", len(rows), "->", len(out))


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_osm()
    fetch_dem()
    fetch_heights()
    fetch_hills()
    fetch_town()
    fetch_extra_footprints()
