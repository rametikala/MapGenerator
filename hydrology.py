"""
Drainage network (Strahler stream orders) and artificial-rain flow-velocity simulation.

Pipeline (all in a metric UTM grid so slopes, areas and velocities are in real units):
    1. Reproject the upscaled DEM (the buffered one, NOT the clipped one) to UTM.
    2. pysheds: fill pits -> fill depressions -> resolve flats -> D8 flow direction.
    3. Streams = cells whose upslope area >= stream_threshold_ha; pysheds gives Strahler order.
    4. "Artificial rain": every cell receives  runoff = C * intensity * cell_area  (m3/s).
       pysheds accumulates that downstream (weighted flow accumulation) -> discharge Q per cell.
    5. Manning's equation (wide-flow approximation) on the D8 down-slope -> velocity per cell.
       Hillslope cells carry sheet flow one cell wide; channel cells widen as 2.7*sqrt(Q).

READ THIS BEFORE TRUSTING THE NUMBERS
    * This is a steady-state, uniform-rain, screening-level model (Rational-method style):
      Q = C * i * A, assuming the rain lasts at least as long as the time of concentration.
      It is not a hydrodynamic model (no infiltration loss curve, no routing in time,
      no channel geometry, no culverts/terraces/roads).
    * The DEM is 30 m data bilinearly upscaled. Upscaling adds no real detail: stream
      positions are only good to about one 30 m cell, and small gullies are invisible.
    * Velocity is only as good as the roughness (n) and runoff coefficient (C) you give it.
      Treat results as relative (where is flow fast / slow), not as measured values.
"""

import math
from pathlib import Path

import numpy as np

# pysheds 0.5 calls np.in1d, which newer NumPy releases removed. Shim it so the
# code works on any NumPy version.
if not hasattr(np, "in1d"):
    np.in1d = lambda a, b, **kw: np.isin(np.ravel(a), b, **kw)

import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import distance_transform_edt
import shapely
from shapely.geometry import MultiLineString
from shapely.ops import linemerge

# pysheds default dirmap order: [N, NE, E, SE, S, SW, W, NW] -> (row offset, col offset)
D8_OFFSETS = {
    64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1),
    4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1),
}
MIN_SLOPE = 0.001          # m/m floor; Manning velocity -> 0 on perfectly flat cells otherwise
MAX_HYDRO_CELLS = 8_000_000  # coarsen the hydrology grid above this to protect memory
MIN_STREAM_CELLS = 4
CHANNEL_WIDTH_COEF = 2.7   # channel width W = 2.7 * Q^0.5 (m, m3/s): generic hydraulic-geometry
                           # relation (Leopold & Maddock type). Replace with local data if you have it.
NODATA_OUT = -9999.0


def _import_pysheds():
    try:
        from pysheds.grid import Grid
        from pysheds.sview import Raster
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pysheds is not installed. Run:  pip install pysheds") from exc
    return Grid, Raster


def union_geom(gdf):
    geom = gdf.geometry
    merged = geom.union_all() if hasattr(geom, "union_all") else geom.unary_union
    return shapely.force_2d(merged)  # KML polygons carry a Z of 0; drop it


# ---------------------------------------------------------------------------
# DEM -> UTM
# ---------------------------------------------------------------------------
def dem_to_utm(dem_path, gdf, out_path, log, max_cells=MAX_HYDRO_CELLS):
    """Reproject the DEM to UTM at (about) its native resolution.

    Returns a dict: crs, transform, shape, res, valid (bool grid), dem (float64, gaps filled).
    Writes a GeoTIFF only when out_path is given. Coarsens (area-averaging) above max_cells.
    """
    utm_crs = gdf.estimate_utm_crs()
    with rasterio.open(dem_path) as src:
        data = src.read(1).astype("float64")
        nodata = src.nodata
        valid_src = np.isfinite(data)
        if nodata is not None:
            valid_src &= data != nodata
        data[~valid_src] = np.nan

        tr, w, h = calculate_default_transform(src.crs, utm_crs, src.width, src.height, *src.bounds)
        native = max(abs(tr.a), abs(tr.e))
        res = native
        resampling = Resampling.bilinear
        if w * h > max_cells:
            res = native * math.sqrt(w * h / max_cells)
            resampling = Resampling.average  # downsampling: average, do not just pick pixels
            log(f"ℹ️ Grid coarsened to {res:.1f} m cells to fit memory/run time.")
        tr, w, h = calculate_default_transform(src.crs, utm_crs, src.width, src.height,
                                               *src.bounds, resolution=res)

        dst = np.full((h, w), np.nan, dtype="float64")
        reproject(source=data, destination=dst, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=np.nan, dst_transform=tr, dst_crs=utm_crs, dst_nodata=np.nan,
                  resampling=resampling)

    valid = np.isfinite(dst)
    if not valid.any():
        raise RuntimeError("Reprojected DEM has no valid cells.")
    if not valid.all():
        # corners/voids: copy nearest valid elevation so the grid is complete.
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        dst = dst[tuple(idx)]

    if out_path is not None:
        profile = dict(driver="GTiff", height=h, width=w, count=1, dtype="float32",
                       crs=utm_crs, transform=tr, nodata=NODATA_OUT)
        with rasterio.open(out_path, "w", **profile) as dest:
            dest.write(dst.astype("float32"), 1)
    return {"crs": utm_crs, "transform": tr, "shape": (h, w), "res": float(res),
            "valid": valid, "dem": dst}


# ---------------------------------------------------------------------------
# Terrain helpers
# ---------------------------------------------------------------------------
def _downslope(z, fdir, res):
    """Slope (m/m) from each cell to its D8 downstream neighbour; MIN_SLOPE where undefined."""
    H, W = z.shape
    slope = np.full(z.shape, np.nan)
    for code, (dr, dc) in D8_OFFSETS.items():
        rr, cc = np.nonzero(fdir == code)
        if rr.size == 0:
            continue
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        dist = res * math.hypot(dr, dc)
        slope[rr[ok], cc[ok]] = (z[rr[ok], cc[ok]] - z[r2[ok], c2[ok]]) / dist
    slope = np.nan_to_num(slope, nan=MIN_SLOPE)
    return np.maximum(slope, MIN_SLOPE)


def manning_velocity(discharge, slope, width, n):
    """Wide-flow Manning: q = Q/width ; h = (q n / sqrt(S))^(3/5) ; v = q / h  (m/s).

    `width` and `n` may be scalars or arrays (hillslope vs channel cells).
    """
    Q = np.asarray(discharge, dtype="float64")
    width = np.broadcast_to(np.asarray(width, dtype="float64"), Q.shape)
    n_arr = np.broadcast_to(np.asarray(n, dtype="float64"), Q.shape)
    v = np.zeros_like(Q)
    pos = Q > 0
    q = Q[pos] / width[pos]
    h = (q * n_arr[pos] / np.sqrt(slope[pos])) ** 0.6
    v[pos] = q / h
    return v


# ---------------------------------------------------------------------------
# Streams -> vector
# ---------------------------------------------------------------------------
def _empty_streams(crs):
    """A valid, empty streams table (geopandas cannot build one from bare empty lists)."""
    return gpd.GeoDataFrame({"order": np.array([], dtype=int), "length_m": np.array([], dtype=float)},
                            geometry=gpd.GeoSeries([], crs=crs), crs=crs)


def _stream_lines(order, fdir, transform, boundary_utm, utm_crs):
    """One (multi)line per Strahler order, clipped to the boundary. Returns GeoDataFrame (UTM)."""
    H, W = order.shape
    rr, cc = np.nonzero(order > 0)
    f = fdir[rr, cc]
    parts = []
    for code, (dr, dc) in D8_OFFSETS.items():
        m = f == code
        r1, c1 = rr[m], cc[m]
        r2, c2 = r1 + dr, c1 + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        r1, c1, r2, c2 = r1[ok], c1[ok], r2[ok], c2[ok]
        parts.append(np.column_stack([
            transform.c + (c1 + 0.5) * transform.a, transform.f + (r1 + 0.5) * transform.e,
            transform.c + (c2 + 0.5) * transform.a, transform.f + (r2 + 0.5) * transform.e,
            order[r1, c1],
        ]))
    if not parts:
        return _empty_streams(utm_crs)
    seg = np.vstack(parts)

    rows = []
    for o in sorted(set(seg[:, 4].astype(int))):
        s = seg[seg[:, 4] == o]
        lines = [((a, b), (c, d)) for a, b, c, d in s[:, :4]]
        geom = linemerge(MultiLineString(lines)).intersection(boundary_utm)
        if geom.is_empty:
            continue
        rows.append({"order": int(o), "length_m": float(geom.length), "geometry": geom})
    if not rows:
        return _empty_streams(utm_crs)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=utm_crs)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_hydrology(upscaled_dem, cropped_dem, gdf, out_dir, rain_scenarios,
                  stream_threshold_ha=5.0, runoff_coef=0.5,
                  manning_overland=0.15, manning_channel=0.05,
                  log=print, progress=None, buffered=None):
    """Compute streams + per-scenario velocity rasters.

    rain_scenarios : dict like {"min": 10.0, "max": 100.0}  (rainfall intensity, mm/hr)
    Returns dict: streams (GeoDataFrame, EPSG:4326), velocity {name: tif path},
                  vectors [paths], stats [str], stream_grid (order raster in UTM, for the simulation)
    """
    Grid, Raster = _import_pysheds()
    progress = progress or (lambda pct: None)
    out_dir = Path(out_dir)
    tmp_dem = out_dir / "_hydro_dem_utm.tif"

    log("💧 Preparing DEM in UTM for hydrology...")
    meta = dem_to_utm(upscaled_dem, gdf, tmp_dem, log)
    utm_crs, tr, (H, W), res, valid = (meta[k] for k in ("crs", "transform", "shape", "res", "valid"))
    log(f"   hydrology grid: {W} x {H} cells at {res:.1f} m")

    try:
        grid = Grid.from_raster(str(tmp_dem))
        dem = grid.read_raster(str(tmp_dem))
        progress(81)
        log("💧 Conditioning DEM (fill pits / depressions / flats)...")
        flooded = grid.fill_depressions(grid.fill_pits(dem))
        try:
            inflated = grid.resolve_flats(flooded)
        except Exception as exc:  # noqa: BLE001 - very flat DEMs can defeat flat resolution
            log(f"⚠️ Flat areas could not be fully resolved ({exc}); continuing without it.")
            inflated = flooded
        fdir = grid.flowdir(inflated)
        acc = grid.accumulation(fdir)
        progress(84)
    finally:
        tmp_dem.unlink(missing_ok=True)

    fdir_a = np.asarray(fdir)
    z = np.asarray(flooded, dtype="float64")
    slope = _downslope(z, fdir_a, res)

    # --- streams + Strahler order -------------------------------------------------
    thr_cells = max(MIN_STREAM_CELLS, int(math.ceil(stream_threshold_ha * 1e4 / res ** 2)))
    stream_mask = acc >= thr_cells
    order = np.asarray(grid.stream_order(fdir, stream_mask)).astype(int)
    order[~np.asarray(stream_mask, dtype=bool)] = 0
    log(f"🌊 Stream threshold: {stream_threshold_ha:g} ha = {thr_cells} cells.")

    boundary_utm = union_geom(gdf.to_crs(utm_crs))
    inside = rasterize([(boundary_utm, 1)], out_shape=(H, W), transform=tr,
                       fill=0, dtype="uint8").astype(bool)

    streams_utm = _stream_lines(order, fdir_a, tr, boundary_utm, utm_crs)
    streams = streams_utm.to_crs("EPSG:4326")
    # streams over the whole buffered area (UTM), for the 3D view
    streams_3d = streams_utm
    if buffered is not None:
        try:
            streams_3d = _stream_lines(order, fdir_a, tr, union_geom(buffered.to_crs(utm_crs)), utm_crs)
        except Exception as exc:  # noqa: BLE001 - only affects the 3D overlay
            log(f"⚠️ Streams in the buffer could not be prepared for 3D ({exc}).")
    stats = []
    max_order = int(streams_utm["order"].max()) if len(streams_utm) else 0
    for _, row in streams_utm.iterrows():
        stats.append(f"order {int(row['order'])}: {row['length_m'] / 1000:.2f} km")
    log("   stream length inside boundary -> " + (", ".join(stats) if stats else "none"))
    if max_order < 3:
        log(f"⚠️ Only {max_order} stream order(s) found inside the boundary. "
            f"Lower the stream threshold (ha) to get 3 orders, or the catchment may be too small.")
    progress(86)

    vectors = []
    if len(streams):
        out = streams.copy()
        out["length_m"] = streams_utm["length_m"].round(1).values
        out["name"] = [f"Stream order {o}" for o in out["order"]]
        gj = out_dir / "streams.geojson"
        out.to_file(gj, driver="GeoJSON")
        vectors.append(gj)
        try:
            import fiona
            fiona.drvsupport.supported_drivers["KML"] = "rw"
            kml = out_dir / "streams.kml"
            kml.unlink(missing_ok=True)
            out[["name", "order", "geometry"]].to_file(kml, driver="KML")
            vectors.append(kml)
        except Exception as exc:  # noqa: BLE001 - KML export is a convenience only
            log(f"⚠️ streams.kml could not be written ({exc}); GeoJSON is available.")

    # --- artificial rain -> discharge -> velocity ----------------------------------
    n_map = np.where(order > 0, manning_channel, manning_overland)
    cell_area = res ** 2
    velocity_files = {}
    with rasterio.open(cropped_dem) as cd:
        c_tr, c_crs, c_shape = cd.transform, cd.crs, (cd.height, cd.width)
        c_data = cd.read(1)
        c_valid = np.isfinite(c_data)
        if cd.nodata is not None:
            c_valid &= c_data != cd.nodata

    for i, (name, mm_hr) in enumerate(rain_scenarios.items()):
        rain_ms = mm_hr / 1000.0 / 3600.0                       # m/s
        runoff = np.where(valid, runoff_coef * rain_ms * cell_area, 0.0)  # m3/s per cell
        weights = Raster(runoff.astype("float64"), viewfinder=fdir.viewfinder)
        Q = np.asarray(grid.accumulation(fdir, weights=weights), dtype="float64")  # m3/s
        # Hillslope: sheet flow, one cell wide. Channels widen with discharge.
        width = np.where(order > 0, np.maximum(res, CHANNEL_WIDTH_COEF * np.sqrt(Q)), res)
        v = manning_velocity(Q, slope, width, n_map)

        q_peak = float(Q[inside].max()) if inside.any() else float("nan")
        v_ch = v[(order > 0) & inside]
        v_hs = v[(order == 0) & inside]
        log(f"🌧️ {name} rainfall {mm_hr:g} mm/hr (C={runoff_coef:g}): "
            f"peak flow {q_peak:.2f} m³/s; channel velocity median "
            f"{np.median(v_ch) if v_ch.size else float('nan'):.2f} / 95th pct "
            f"{np.percentile(v_ch, 95) if v_ch.size else float('nan'):.2f} m/s; "
            f"hillslope median {np.median(v_hs) if v_hs.size else float('nan'):.3f} m/s")

        dst = np.full(c_shape, np.nan, dtype="float32")
        reproject(source=v.astype("float32"), destination=dst, src_transform=tr, src_crs=utm_crs,
                  dst_transform=c_tr, dst_crs=c_crs, src_nodata=np.nan, dst_nodata=np.nan,
                  resampling=Resampling.nearest)
        dst[~c_valid] = np.nan
        path = out_dir / f"velocity_{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=c_shape[0], width=c_shape[1],
                           count=1, dtype="float32", crs=c_crs, transform=c_tr,
                           nodata=NODATA_OUT) as dest:
            dest.write(np.nan_to_num(dst, nan=NODATA_OUT), 1)
        velocity_files[name] = path
        progress(86 + int(6 * (i + 1) / len(rain_scenarios)))

    return {"streams": streams, "velocity": velocity_files, "vectors": vectors, "stats": stats,
            "stream_grid": {"order": order, "transform": tr, "crs": utm_crs},
            "streams_3d": streams_3d}
