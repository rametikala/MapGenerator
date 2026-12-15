"""
Choose the best local DEM for an AOI and prepare it for the terrain/hydrology pipeline.

How "best" is decided
    1. Every raster found (GeoTIFF / IMG / HGT) is described from its metadata: CRS, footprint,
       resolution in metres. Files with no CRS or a rotated grid are skipped (with a log line).
    2. Every candidate is scored on a common WGS84 sample grid over the buffered AOI:
         aoi_cov : fraction of the AOI polygon that has real (non-nodata) elevation
         buf_cov : same, for the buffered AOI (the area hydrology needs for upstream flow)
       Candidates are single files AND mosaics of neighbouring tiles of similar resolution.
    3. Ranking:  full coverage (AOI >= 99 % and buffer >= 95 %)  beats  partial coverage;
       then the finest resolution wins (differences under ~5 % are a tie);
       then fewer files; then higher coverage.
    4. If nothing covers at least 95 % of the AOI itself, it raises an error instead of
       quietly producing maps from a partial DEM.

Limits you should know about
    * It cannot know the vertical unit or datum. A DEM in feet, or one with a geoid offset,
      will run fine and give wrong slopes/velocities. The elevation range is logged so you can
      sanity-check it.
    * Zero-filled voids (instead of a nodata value) look like valid ground to this code.
    * Different-vintage tiles are mosaicked as-is; seams between them are not blended.
"""

import math
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

DEM_EXTENSIONS = {".tif", ".tiff", ".img", ".hgt"}  # .vrt is excluded on purpose (can point anywhere)
MAX_FILES = 5000
SAMPLE_CELLS = 400
FULL_AOI, MIN_AOI, MIN_BUFFER = 0.99, 0.95, 0.95
SIMILAR_RES = 1.25          # tiles within this factor of each other may be mosaicked together
MAX_PREP_CELLS = 40_000_000  # coarsen the prepared DEM above this (memory guard)
NODATA_OUT = -9999.0


def _union(geoms):
    merged = geoms.union_all() if hasattr(geoms, "union_all") else geoms.unary_union
    return shapely.force_2d(merged)


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------
def find_dem_files(paths):
    """Expand files/folders into a sorted, de-duplicated list of candidate raster paths."""
    found = {}
    for p in paths:
        p = Path(p).expanduser()
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and f.suffix.lower() in DEM_EXTENSIONS:
                    found[f.resolve()] = f
                if len(found) > MAX_FILES:
                    raise ValueError(f"More than {MAX_FILES} DEM files found; point to a smaller folder.")
        elif p.is_file() and p.suffix.lower() in DEM_EXTENSIONS:
            found[p.resolve()] = p
    return [found[k] for k in sorted(found)]


def _describe(path, log):
    """Cheap metadata read. Returns a dict or None if the file is unusable."""
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                log(f"   skip {Path(path).name}: no CRS stored in the file")
                return None
            t = src.transform
            if t.b or t.d:
                log(f"   skip {Path(path).name}: rotated/skewed grid is not supported")
                return None
            bounds, crs = src.bounds, src.crs
            if crs.is_geographic:
                lat = (bounds.top + bounds.bottom) / 2
                res_m = math.sqrt(abs(t.a) * 111320 * math.cos(math.radians(lat)) * abs(t.e) * 110574)
            else:
                try:
                    factor = crs.linear_units_factor[1]
                except Exception:  # noqa: BLE001 - older rasterio
                    factor = 1.0
                res_m = math.sqrt(abs(t.a) * abs(t.e)) * factor
            return {"path": Path(path), "res_m": float(res_m), "crs": crs,
                    "bounds": bounds, "nodata": src.nodata}
    except Exception as exc:  # noqa: BLE001 - unreadable file: report and move on
        log(f"   skip {Path(path).name}: cannot be read ({exc})")
        return None


# ---------------------------------------------------------------------------
# scoring on a common WGS84 sample grid
# ---------------------------------------------------------------------------
def _sample_grid(bounds):
    w, s, e, n = bounds
    cols = SAMPLE_CELLS
    rows = max(8, min(SAMPLE_CELLS * 2, int(round(SAMPLE_CELLS * (n - s) / max(e - w, 1e-12)))))
    return from_bounds(w, s, e, n, cols, rows), (rows, cols)


def _valid_on_grid(info, transform, shape):
    """Boolean grid: where this file has real elevation values."""
    dst = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(info["path"]) as src:
        reproject(source=rasterio.band(src, 1), destination=dst,
                  dst_transform=transform, dst_crs="EPSG:4326",
                  dst_nodata=np.nan, resampling=Resampling.nearest)
    return np.isfinite(dst)


def _fraction(valid, mask):
    n = int(mask.sum())
    return float(valid[mask].mean()) if n else 0.0


def choose_dem(paths, aoi_geoms, buffered_geoms, log=print):
    """Return the best candidate dict: files, res_m, aoi_cov, buf_cov, description.

    aoi_geoms / buffered_geoms : GeoSeries/GeoDataFrame geometry in EPSG:4326.
    """
    files = find_dem_files(paths)
    if not files:
        raise ValueError("No DEM files found. Supported types: "
                         + ", ".join(sorted(DEM_EXTENSIONS)) + ".")
    log(f"🗺️ Scanning {len(files)} local DEM file(s)...")
    infos = [i for i in (_describe(f, log) for f in files) if i]
    if not infos:
        raise ValueError("None of the local DEM files could be used (see log).")

    aoi = _union(aoi_geoms.geometry if hasattr(aoi_geoms, "geometry") else aoi_geoms)
    buf = _union(buffered_geoms.geometry if hasattr(buffered_geoms, "geometry") else buffered_geoms)
    transform, shape = _sample_grid(buf.bounds)
    aoi_mask = rasterize([(aoi, 1)], out_shape=shape, transform=transform, fill=0,
                         dtype="uint8").astype(bool)
    buf_mask = rasterize([(buf, 1)], out_shape=shape, transform=transform, fill=0,
                         dtype="uint8").astype(bool)
    if not aoi_mask.any():  # AOI smaller than one sample cell: sample its centre
        col, row = ~transform * (aoi.centroid.x, aoi.centroid.y)
        aoi_mask[min(max(int(row), 0), shape[0] - 1), min(max(int(col), 0), shape[1] - 1)] = True

    grids = {}
    for info in infos:
        valid = _valid_on_grid(info, transform, shape)
        if valid[buf_mask].any():
            grids[info["path"]] = (info, valid)
        else:
            log(f"   {info['path'].name}: does not overlap the AOI")
    if not grids:
        raise ValueError("None of the local DEM files overlap the AOI (check CRS and location).")

    # candidate sets: each file alone, plus "tiles of similar resolution" mosaics
    options = {}
    members = [g[0] for g in grids.values()]
    for seed in members:
        like = [m for m in members
                if seed["res_m"] / SIMILAR_RES <= m["res_m"] <= seed["res_m"] * SIMILAR_RES]
        for group in ([seed], like):
            key = frozenset(m["path"] for m in group)
            if key in options:
                continue
            union = np.zeros(shape, dtype=bool)
            for m in group:
                union |= grids[m["path"]][1]
            kept = [m for m in group if (grids[m["path"]][1] & buf_mask).any()]
            options[key] = {
                "files": sorted((m["path"] for m in kept), key=lambda p: grids[p][0]["res_m"]),
                "res_m": max(m["res_m"] for m in kept),
                "aoi_cov": _fraction(union, aoi_mask),
                "buf_cov": _fraction(union, buf_mask),
            }

    def rank(o):
        tier = 2 if (o["aoi_cov"] >= FULL_AOI and o["buf_cov"] >= MIN_BUFFER) \
            else 1 if o["aoi_cov"] >= MIN_AOI else 0
        res_bucket = round(math.log(max(o["res_m"], 0.01)) / math.log(1.05))
        return (tier, -res_bucket, -len(o["files"]), o["aoi_cov"], o["buf_cov"])

    ranked = sorted(options.values(), key=rank, reverse=True)
    for o in ranked[:6]:
        names = ", ".join(p.name for p in o["files"][:3]) + (" ..." if len(o["files"]) > 3 else "")
        log(f"   candidate: {names} | {o['res_m']:.1f} m | AOI {o['aoi_cov']:.0%} | buffer {o['buf_cov']:.0%}")

    best = ranked[0]
    if best["aoi_cov"] < MIN_AOI:
        raise ValueError(
            f"No local DEM covers the AOI well enough. Best candidate covers only "
            f"{best['aoi_cov']:.0%} of the boundary with valid elevation (need at least "
            f"{MIN_AOI:.0%}). Add the missing tile(s), or remove the local DEM files to "
            f"download a DEM instead.")

    n = len(best["files"])
    names = best["files"][0].name if n == 1 else f"{best['files'][0].name} +{n - 1} more (mosaic)"
    best["label"] = names
    best["description"] = (f"Local DEM used: {names}, about {best['res_m']:.1f} m resolution, "
                           f"valid data over {best['aoi_cov']:.0%} of the boundary and "
                           f"{best['buf_cov']:.0%} of the buffer.")
    best["warnings"] = []
    if best["aoi_cov"] < FULL_AOI:
        best["warnings"].append(
            f"The chosen DEM has gaps inside the boundary ({best['aoi_cov']:.0%} valid); "
            f"maps will show holes there and streams may break.")
    if best["buf_cov"] < MIN_BUFFER:
        best["warnings"].append(
            f"The chosen DEM covers only {best['buf_cov']:.0%} of the buffer around the boundary. "
            f"Water arriving from outside it is missed, so stream and discharge values near the "
            f"edge are underestimated.")
    log("✅ " + best["description"])
    return best


# ---------------------------------------------------------------------------
# prepare dem.tif (EPSG:4326, the format the rest of the pipeline expects)
# ---------------------------------------------------------------------------
def prepare_dem(files, bounds_wgs84, res_m, output, log=print):
    """Clip + reproject the chosen file(s) to a north-up EPSG:4326 GeoTIFF at ~native resolution."""
    w, s, e, n = bounds_wgs84
    res_deg = res_m / 111000.0
    width = max(2, int(math.ceil((e - w) / res_deg)))
    height = max(2, int(math.ceil((n - s) / res_deg)))
    resampling = Resampling.bilinear
    if width * height > MAX_PREP_CELLS:
        k = math.sqrt(width * height / MAX_PREP_CELLS)
        width, height = max(2, int(width / k)), max(2, int(height / k))
        resampling = Resampling.average
        log(f"⚠️ Area is large for this DEM resolution; resampled to {width} x {height} cells "
            f"(about {res_m * k:.1f} m) to fit memory.")
    transform = from_bounds(w, s, e, n, width, height)

    out = np.full((height, width), np.nan, dtype="float32")
    for f in files:  # finest first; coarser files only fill what is still empty
        tmp = np.full((height, width), np.nan, dtype="float32")
        with rasterio.open(f) as src:
            reproject(source=rasterio.band(src, 1), destination=tmp,
                      dst_transform=transform, dst_crs="EPSG:4326",
                      dst_nodata=np.nan, resampling=resampling)
        fill = ~np.isfinite(out) & np.isfinite(tmp)
        out[fill] = tmp[fill]

    if not np.isfinite(out).any():
        raise RuntimeError("The selected DEM produced no valid cells for this area.")
    lo, hi = float(np.nanmin(out)), float(np.nanmax(out))
    log(f"   local DEM elevation range inside the buffered area: {lo:.1f} to {hi:.1f} "
        f"(assumed metres; check this looks right)")
    with rasterio.open(output, "w", driver="GTiff", height=height, width=width, count=1,
                       dtype="float32", crs="EPSG:4326", transform=transform,
                       nodata=NODATA_OUT) as dst:
        dst.write(np.nan_to_num(out, nan=NODATA_OUT), 1)
    log(f"✅ Prepared {Path(output).name} from local DEM ({width} x {height} cells)")
    return str(output)
