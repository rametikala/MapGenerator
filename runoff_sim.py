"""
Surface-water (rain-on-grid) simulation for runoff and waterlogging, including near-flat land.

Why this exists
    D8 flow routing (pysheds) needs the terrain to slope. On flat ground it has to invent flow
    directions, so streams there are mostly DEM noise. This module instead solves 2D shallow-water
    flow on the DEM, so water spreads, pools in low spots and drains slowly across flats, which is
    exactly what waterlogging is.

Model
    * Local-inertial 2D shallow-water scheme (Bates et al. 2010, the LISFLOOD-FP "acceleration"
      formulation), 4-neighbour fluxes, Manning friction, adaptive CFL time step.
    * Rain: uniform, intensity * runoff coefficient, for `rain_duration_min`; then the model keeps
      running for the same length of time with no rain (drain-down).
    * Streams found by the drainage step (if any) are included as channel cells with the lower
      channel roughness; with no streams every cell uses the overland roughness.
    * Open boundary: a ring of sink cells just outside the grid, so water can leave downhill
      (no artificial ponding at the low edge of the domain).
    * Mass balance (rain = stored + outflow) is checked and reported.

What it can and cannot tell you
    * Depths are only meaningful if the DEM resolves the relief. SRTM/Copernicus 30 m data has
      vertical noise of the order of 1-3 m (relative) -- larger than the relief of real flat land --
      so ponding there mostly shows DEM noise. Use a high-resolution local DEM (LiDAR / drone) for
      waterlogging work.
    * Infiltration is crudely represented by the runoff coefficient (fraction of rain that runs
      off). For saturated, waterlogged soil use C close to 1 (worst case).
    * No sewers, culverts, canals, pumping, evaporation, groundwater or buildings.
    * The grid is coarsened to at most SIM_MAX_CELLS cells to keep run time sensible.
"""

import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject

import hydrology

G = 9.81
ALPHA = 0.7               # CFL safety factor
DT_MAX, DT_MIN = 20.0, 0.25
HFLOW_MIN = 1e-4          # m; below this no flux between two cells
THETA = 0.7               # flux smoothing (Bates et al. 2010); damps grid-scale oscillations
MAX_STEPS = 25000
SIM_MAX_CELLS = 250_000
BOUNDARY_MIN_SLOPE = 0.001
FLOOD_DEPTH = 0.10        # m, "flooded at peak"
WATERLOG_DEPTH = 0.05     # m, "still waterlogged after drain-down"
VISIBLE_DEPTH = 0.005     # m, below this the map shows no water
NODATA_OUT = -9999.0


# ---------------------------------------------------------------------------
# core solver
# ---------------------------------------------------------------------------
try:  # numba is already a pysheds dependency; fall back to numpy if it is missing
    from numba import njit
    _HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    _HAVE_NUMBA = False


def _step_numpy(h, zp, qx, qy, n2x, n2y, zmax_x, zmax_y, hmax, dx, dt, rain, *scratch):
    """One time step (vectorised numpy). Updates h, qx, qy, hmax in place; returns max depth."""
    Hp, Wp = h.shape
    raining = rain > 0
    ws = zp + h
    # ---- x-direction fluxes
    hf = np.maximum(np.maximum(ws[:, :-1], ws[:, 1:]) - zmax_x, 0.0)
    wet = hf > HFLOW_MIN
    hs = np.where(wet, hf, 1.0)
    slope = (ws[:, 1:] - ws[:, :-1]) / dx
    qs = qx.copy()
    qs[:, 1:-1] = THETA * qx[:, 1:-1] + 0.5 * (1 - THETA) * (qx[:, :-2] + qx[:, 2:])
    qx[:] = np.where(wet, (qs - G * hf * dt * slope)
                     / (1.0 + G * dt * n2x * np.abs(qs) / (hs * hs * np.cbrt(hs))), 0.0)
    # ---- y-direction fluxes
    hf = np.maximum(np.maximum(ws[:-1, :], ws[1:, :]) - zmax_y, 0.0)
    wet = hf > HFLOW_MIN
    hs = np.where(wet, hf, 1.0)
    slope = (ws[1:, :] - ws[:-1, :]) / dx
    qs = qy.copy()
    qs[1:-1, :] = THETA * qy[1:-1, :] + 0.5 * (1 - THETA) * (qy[:-2, :] + qy[2:, :])
    qy[:] = np.where(wet, (qs - G * hf * dt * slope)
                     / (1.0 + G * dt * n2y * np.abs(qs) / (hs * hs * np.cbrt(hs))), 0.0)
    # ---- limiter: a cell cannot give away more water than it holds
    out = np.zeros((Hp, Wp))
    out[:, :-1] += np.maximum(qx, 0.0)
    out[:, 1:] += np.maximum(-qx, 0.0)
    out[:-1, :] += np.maximum(qy, 0.0)
    out[1:, :] += np.maximum(-qy, 0.0)
    need = out * dt / dx
    rain_add = np.zeros((Hp, Wp))
    if raining:
        rain_add[1:-1, 1:-1] = rain * dt
    avail = h + rain_add
    scale = np.where(need > avail, avail / np.where(need > 0, need, 1.0), 1.0)
    qx *= np.where(qx > 0, scale[:, :-1], scale[:, 1:])
    qy *= np.where(qy > 0, scale[:-1, :], scale[1:, :])
    # ---- continuity
    div = np.zeros((Hp, Wp))
    div[:, :-1] += qx
    div[:, 1:] -= qx
    div[:-1, :] += qy
    div[1:, :] -= qy
    h += rain_add - dt * div / dx
    np.maximum(h, 0.0, out=h)
    np.maximum(hmax, h, out=hmax)
    return float(h[1:-1, 1:-1].max())


if _HAVE_NUMBA:
    from numba import prange

    @njit(cache=True, parallel=True)
    def _step_numba(h, zp, qx, qy, n2x, n2y, zmax_x, zmax_y, hmax, dx, dt, rain,
                    qxn, qyn, scale):
        """Same scheme as _step_numpy, fused into compiled, row-parallel loops (race-free:
        every pass only writes its own cell/face)."""
        Hp, Wp = h.shape
        rowmax = np.zeros(Hp)
        for i in prange(Hp):                      # x faces
            for j in range(Wp - 1):
                wl = zp[i, j] + h[i, j]
                wr = zp[i, j + 1] + h[i, j + 1]
                hf = max(wl, wr) - zmax_x[i, j]
                v = 0.0
                if hf > HFLOW_MIN:
                    q = qx[i, j]
                    if 0 < j < Wp - 2:
                        q = THETA * q + 0.5 * (1.0 - THETA) * (qx[i, j - 1] + qx[i, j + 1])
                    v = (q - G * hf * dt * (wr - wl) / dx) / (
                        1.0 + G * dt * n2x[i, j] * abs(q) / (hf * hf * np.cbrt(hf)))
                qxn[i, j] = v
        for i in prange(Hp - 1):                  # y faces
            for j in range(Wp):
                wu = zp[i, j] + h[i, j]
                wd = zp[i + 1, j] + h[i + 1, j]
                hf = max(wu, wd) - zmax_y[i, j]
                v = 0.0
                if hf > HFLOW_MIN:
                    q = qy[i, j]
                    if 0 < i < Hp - 2:
                        q = THETA * q + 0.5 * (1.0 - THETA) * (qy[i - 1, j] + qy[i + 1, j])
                    v = (q - G * hf * dt * (wd - wu) / dx) / (
                        1.0 + G * dt * n2y[i, j] * abs(q) / (hf * hf * np.cbrt(hf)))
                qyn[i, j] = v
        for i in prange(Hp):                      # limiter: per-cell outflow (gather form)
            for j in range(Wp):
                o = 0.0
                if j < Wp - 1:
                    o += max(qxn[i, j], 0.0)
                if j > 0:
                    o += max(-qxn[i, j - 1], 0.0)
                if i < Hp - 1:
                    o += max(qyn[i, j], 0.0)
                if i > 0:
                    o += max(-qyn[i - 1, j], 0.0)
                r = rain * dt if (0 < i < Hp - 1 and 0 < j < Wp - 1) else 0.0
                avail = h[i, j] + r
                nd = o * dt / dx
                scale[i, j] = avail / nd if (nd > avail and nd > 0.0) else 1.0
        for i in prange(Hp):
            for j in range(Wp - 1):
                v = qxn[i, j]
                qx[i, j] = v * (scale[i, j] if v > 0 else scale[i, j + 1])
        for i in prange(Hp - 1):
            for j in range(Wp):
                v = qyn[i, j]
                qy[i, j] = v * (scale[i, j] if v > 0 else scale[i + 1, j])
        for i in prange(Hp):                      # continuity + running max
            m = 0.0
            for j in range(Wp):
                d = 0.0
                if j < Wp - 1:
                    d += qx[i, j]
                if j > 0:
                    d -= qx[i, j - 1]
                if i < Hp - 1:
                    d += qy[i, j]
                if i > 0:
                    d -= qy[i - 1, j]
                inner = 0 < i < Hp - 1 and 0 < j < Wp - 1
                v = h[i, j] + dt * ((rain if inner else 0.0) - d / dx)
                if v < 0.0:
                    v = 0.0
                h[i, j] = v
                if v > hmax[i, j]:
                    hmax[i, j] = v
                if inner and v > m:
                    m = v
            rowmax[i] = m
        return rowmax.max()


def simulate(z, n_map, dx, rain_ms, t_rain, t_total, snapshot_times=(), log=print,
             progress=None):
    """Run the shallow-water simulation on a north-up grid. Returns a dict of results.

    z, n_map : (H, W) elevation (m) and Manning n; dx : cell size (m)
    rain_ms  : effective rain (m/s) applied for t < t_rain; t_total : end of simulation (s)
    """
    H, W = z.shape
    if H < 3 or W < 3:
        raise ValueError("Grid too small for the surface-water simulation.")
    Hp, Wp = H + 2, W + 2

    # --- padded domain: ring of sink cells so water can leave downhill -----------------
    smin = BOUNDARY_MIN_SLOPE * dx
    zp = np.empty((Hp, Wp))
    zp[1:-1, 1:-1] = z
    zp[0, 1:-1] = z[0] - np.maximum(z[1] - z[0], smin)
    zp[-1, 1:-1] = z[-1] - np.maximum(z[-2] - z[-1], smin)
    zp[1:-1, 0] = z[:, 0] - np.maximum(z[:, 1] - z[:, 0], smin)
    zp[1:-1, -1] = z[:, -1] - np.maximum(z[:, -2] - z[:, -1], smin)
    zp[0, 0], zp[0, -1], zp[-1, 0], zp[-1, -1] = zp[0, 1], zp[0, -2], zp[-1, 1], zp[-1, -2]
    npad = np.pad(n_map, 1, mode="edge")


    n2x = (0.5 * (npad[:, :-1] + npad[:, 1:])) ** 2
    n2y = (0.5 * (npad[:-1, :] + npad[1:, :])) ** 2
    zmax_x = np.maximum(zp[:, :-1], zp[:, 1:])
    zmax_y = np.maximum(zp[:-1, :], zp[1:, :])

    advance = _step_numba if _HAVE_NUMBA else _step_numpy
    scratch = (np.zeros((Hp, Wp - 1)), np.zeros((Hp - 1, Wp)), np.zeros((Hp, Wp)))  # qxn, qyn, scale
    hm_now = 0.0
    h = np.zeros((Hp, Wp))
    qx = np.zeros((Hp, Wp - 1))
    qy = np.zeros((Hp - 1, Wp))
    hmax = np.zeros((Hp, Wp))

    snap_times = sorted(set(float(t) for t in snapshot_times) | {float(t_rain), float(t_total)})
    snapshots, end_rain = {}, None
    rain_vol = out_vol = 0.0
    out_t, out_cum = [0.0], [0.0]   # cumulative outflow, for a smoothed peak
    n_interior = H * W
    cell_area = dx * dx
    t, step = 0.0, 0
    if 0.0 in snap_times:
        snapshots[0.0] = np.zeros((H, W), dtype="float32")

    while t < t_total - 1e-9:
        if step >= MAX_STEPS:
            raise RuntimeError(
                f"Simulation needed more than {MAX_STEPS} time steps (very deep water or very "
                f"small cells). Shorten the rain duration or use a lower rainfall intensity.")
        raining = t < t_rain - 1e-9
        hm = hm_now
        dt = min(DT_MAX, ALPHA * dx / math.sqrt(G * max(hm, 1e-3)))
        dt = max(dt, DT_MIN)
        nxt = min([x for x in snap_times if x > t + 1e-9] + [t_total])
        dt = min(dt, nxt - t)

        hm_now = advance(h, zp, qx, qy, n2x, n2y, zmax_x, zmax_y, hmax, dx, dt,
                         rain_ms if raining else 0.0, *scratch)

        # ---- sink ring: count and remove what left the domain
        leaving = float(h[0, :].sum() + h[-1, :].sum() + h[1:-1, 0].sum()
                        + h[1:-1, -1].sum()) * cell_area
        out_vol += leaving
        h[0, :] = 0.0
        h[-1, :] = 0.0
        h[:, 0] = 0.0
        h[:, -1] = 0.0
        if raining:
            rain_vol += rain_ms * dt * n_interior * cell_area

        t += dt
        step += 1
        out_t.append(t)
        out_cum.append(out_vol)

        for ts in snap_times:
            if abs(t - ts) < 1e-6 and ts not in snapshots:
                snapshots[ts] = h[1:-1, 1:-1].astype("float32")
                if abs(ts - t_rain) < 1e-6:
                    hc = np.maximum(h[1:-1, 1:-1], 1e-6)
                    qxc = 0.5 * (qx[1:-1, :-1] + qx[1:-1, 1:])
                    qyc = 0.5 * (qy[:-1, 1:-1] + qy[1:, 1:-1])
                    end_rain = {
                        "depth": h[1:-1, 1:-1].copy(),
                        "vx": qxc / hc,       # east (+)
                        "vy": -qyc / hc,      # north (+): rows increase southward
                    }
        if progress and step % 50 == 0:
            progress(min(t / t_total, 1.0))

    # peak outflow as a 5-minute running mean (step-to-step values are noisy)
    ot, oc = np.array(out_t), np.array(out_cum)
    win = min(300.0, t_total)
    grid_t = np.linspace(win, t_total, 400)
    peak_out = float(np.max((np.interp(grid_t, ot, oc) - np.interp(grid_t - win, ot, oc)) / win))
    stored = float(h[1:-1, 1:-1].sum()) * cell_area
    err = abs(rain_vol - out_vol - stored) / rain_vol if rain_vol > 0 else 0.0
    return {
        "hmax": hmax[1:-1, 1:-1], "hfinal": h[1:-1, 1:-1].copy(), "end_rain": end_rain,
        "snapshots": [(ts, snapshots[ts]) for ts in sorted(snapshots)],
        "steps": step, "rain_vol": rain_vol, "out_vol": out_vol, "stored_vol": stored,
        "mass_error": err, "peak_out": peak_out,
    }


# ---------------------------------------------------------------------------
# pipeline entry point
# ---------------------------------------------------------------------------
def _to_cropped_grid(arr, tr, crs, cropped_dem_path, c_valid, resampling=Resampling.bilinear):
    with rasterio.open(cropped_dem_path) as cd:
        dst = np.full((cd.height, cd.width), np.nan, dtype="float32")
        reproject(source=arr.astype("float32"), destination=dst, src_transform=tr, src_crs=crs,
                  dst_transform=cd.transform, dst_crs=cd.crs, src_nodata=np.nan,
                  dst_nodata=np.nan, resampling=resampling)
    dst[~c_valid] = np.nan
    return dst


def _write_tif(path, arr, cropped_dem_path):
    with rasterio.open(cropped_dem_path) as cd:
        with rasterio.open(path, "w", driver="GTiff", height=cd.height, width=cd.width, count=1,
                           dtype="float32", crs=cd.crs, transform=cd.transform,
                           nodata=NODATA_OUT) as dest:
            dest.write(np.nan_to_num(arr, nan=NODATA_OUT).astype("float32"), 1)


def prepare_domain(upscaled_dem, gdf, buffered=None, stream_grid=None,
                   manning_overland=0.15, manning_channel=0.05, log=print):
    """DEM on a metric grid + masks: AOI (inside), AOI+buffer, and stream cells (if any)."""
    meta = hydrology.dem_to_utm(upscaled_dem, gdf, None, log, max_cells=SIM_MAX_CELLS)
    z, res, tr, crs, valid = meta["dem"], meta["res"], meta["transform"], meta["crs"], meta["valid"]
    H, W = z.shape
    boundary = hydrology.union_geom(gdf.to_crs(crs))
    inside = rasterize([(boundary, 1)], out_shape=(H, W), transform=tr, fill=0,
                       dtype="uint8").astype(bool)
    if not inside.any():
        raise RuntimeError("The boundary is smaller than one simulation cell.")
    buffer_geom = hydrology.union_geom(buffered.to_crs(crs)) if buffered is not None else boundary
    buffer_mask = rasterize([(buffer_geom, 1)], out_shape=(H, W), transform=tr, fill=0,
                            dtype="uint8").astype(bool) | inside

    stream_mask = np.zeros((H, W), dtype=bool)
    if stream_grid is not None and (stream_grid["order"] > 0).any():
        src = (stream_grid["order"] > 0).astype("uint8")
        dst = np.zeros((H, W), dtype="uint8")
        reproject(source=src, destination=dst, src_transform=stream_grid["transform"],
                  src_crs=stream_grid["crs"], dst_transform=tr, dst_crs=crs,
                  resampling=getattr(Resampling, "max", Resampling.nearest))
        stream_mask = dst.astype(bool)
    return {"z": z, "res": res, "tr": tr, "crs": crs, "valid": valid, "inside": inside,
            "buffer_mask": buffer_mask, "stream_mask": stream_mask,
            "boundary": boundary, "buffer_geom": buffer_geom}


def view_from_domain(dom, snapshots=(), mm_hr=None, name="", t_rain=0.0, streams_utm=None):
    """Data handed to the 3D viewer (snapshots may be empty: terrain-only model)."""
    return {"z": dom["z"], "snapshots": list(snapshots), "inside": dom["inside"],
            "buffer_mask": dom["buffer_mask"], "res": dom["res"], "transform": dom["tr"],
            "boundary": dom["boundary"], "buffer_geom": dom["buffer_geom"],
            "streams_utm": streams_utm, "mm_hr": mm_hr, "name": name, "t_rain": t_rain}


def run_surface_simulation(upscaled_dem, cropped_dem, gdf, out_dir, rain_scenarios,
                           rain_duration_min=60.0, runoff_coef=0.5,
                           manning_overland=0.15, manning_channel=0.05,
                           stream_grid=None, coarse_dem=True, snapshot_count=24,
                           log=print, progress=None, buffered=None, streams_utm=None):
    """Run the simulation for each rainfall scenario.

    rain_scenarios : {"min": mm/hr, "max": mm/hr}
    stream_grid    : hydrology result["stream_grid"] (or None / no streams -> open-ground runoff)
    Returns dict: scenarios {name: arrays on the cropped DEM grid + stats}, rasters [paths],
                  notes [str], warnings [str], view3d (data for the 3D viewer, last scenario).
    """
    progress = progress or (lambda f: None)
    out_dir = Path(out_dir)
    notes, warnings = [], []

    dom = prepare_domain(upscaled_dem, gdf, buffered, stream_grid, manning_overland,
                         manning_channel, log)
    z, res, tr, crs, inside, stream_mask = (dom[k] for k in
                                            ("z", "res", "tr", "crs", "inside", "stream_mask"))
    H, W = z.shape
    log(f"🌧️ Surface-water simulation grid: {W} x {H} cells at {res:.1f} m")

    if stream_mask.any():
        mode = (f"Drainage network included in the simulation as channel cells "
                f"(n={manning_channel:g}); {stream_mask[inside].mean():.1%} of the area is channel.")
    else:
        mode = ("No drainage network was found, so rain was simulated as surface runoff over "
                "open ground (n=%g everywhere)." % manning_overland)
    notes.append(mode)
    log("ℹ️ " + mode)
    n_map = np.where(stream_mask, manning_channel, manning_overland)

    # --- is this really flat land? ------------------------------------------------------
    gy, gx = np.gradient(z, res)
    med_slope = float(np.median(np.hypot(gx, gy)[inside]))
    relief = float(np.percentile(z[inside], 95) - np.percentile(z[inside], 5))
    flat = med_slope < 0.005
    if flat:
        notes.append(f"Terrain is near-flat (median slope {med_slope:.2%}, relief {relief:.1f} m). "
                     f"D8 stream lines on flat ground are unreliable; rely on the water-depth maps.")
    if coarse_dem and relief < 5.0:
        warnings.append(
            f"Relief inside the boundary is only {relief:.1f} m, but this DEM's vertical noise is "
            f"typically 1-3 m. The ponding locations shown mostly reflect DEM noise. For "
            f"waterlogging work use a high-resolution local DEM (LiDAR or drone survey).")

    c_valid = None
    with rasterio.open(cropped_dem) as cd:
        d = cd.read(1)
        c_valid = np.isfinite(d)
        if cd.nodata is not None:
            c_valid &= d != cd.nodata

    t_rain = float(rain_duration_min) * 60.0
    t_total = 2.0 * t_rain                       # equal-length drain-down after the rain
    snap_t = np.linspace(0.0, t_total, snapshot_count + 1)
    results, rasters, view3d = {}, [], None
    names = list(rain_scenarios)
    for i, name in enumerate(names):
        mm_hr = rain_scenarios[name]
        rain_ms = runoff_coef * mm_hr / 1000.0 / 3600.0
        log(f"🌧️ Simulating {name} rainfall: {mm_hr:g} mm/hr x {rain_duration_min:g} min "
            f"(effective {runoff_coef * mm_hr:g} mm/hr), then {rain_duration_min:g} min drain-down...")
        sim = simulate(z, n_map, res, rain_ms, t_rain, t_total, snapshot_times=snap_t, log=log,
                       progress=lambda f, i=i: progress((i + f) / len(names)))
        if sim["mass_error"] > 0.02:
            warnings.append(f"Mass-balance error of {sim['mass_error']:.1%} in the {name} "
                            f"simulation; treat its depths with extra caution.")

        cell = res * res
        hm, hf = sim["hmax"], sim["hfinal"]
        stats = {
            "flood_ha": float(((hm >= FLOOD_DEPTH) & inside).sum() * cell / 1e4),
            "waterlog_ha": float(((hf >= WATERLOG_DEPTH) & inside).sum() * cell / 1e4),
            "aoi_ha": float(inside.sum() * cell / 1e4),
            "max_depth": float(hm[inside].max()),
            "retained_m3": float(hf[inside].sum() * cell),
            "rain_m3": float(rain_ms * t_rain * inside.sum() * cell),
        }
        stats["flood_pct"] = 100 * stats["flood_ha"] / stats["aoi_ha"]
        stats["waterlog_pct"] = 100 * stats["waterlog_ha"] / stats["aoi_ha"]
        log(f"   {name}: peak depth {stats['max_depth']:.2f} m; flooded (>= {FLOOD_DEPTH * 100:.0f} cm) "
            f"{stats['flood_ha']:.1f} ha ({stats['flood_pct']:.0f}%); still waterlogged "
            f"(>= {WATERLOG_DEPTH * 100:.0f} cm after drain-down) {stats['waterlog_ha']:.1f} ha "
            f"({stats['waterlog_pct']:.0f}%); {sim['steps']} steps; mass error "
            f"{sim['mass_error']:.2%}; peak outflow {sim['peak_out']:.2f} m3/s")

        er = sim["end_rain"] or {"depth": hf, "vx": np.zeros_like(hf), "vy": np.zeros_like(hf)}
        speed = np.where(er["depth"] > VISIBLE_DEPTH, np.hypot(er["vx"], er["vy"]), np.nan)
        arrays = {
            "hmax": _to_cropped_grid(hm, tr, crs, cropped_dem, c_valid),
            "hfinal": _to_cropped_grid(hf, tr, crs, cropped_dem, c_valid),
            "depth_end_rain": _to_cropped_grid(er["depth"], tr, crs, cropped_dem, c_valid),
            "speed": _to_cropped_grid(speed, tr, crs, cropped_dem, c_valid),
            "vx": _to_cropped_grid(er["vx"], tr, crs, cropped_dem, c_valid),
            "vy": _to_cropped_grid(er["vy"], tr, crs, cropped_dem, c_valid),
        }
        for key, label in (("hmax", "max"), ("hfinal", "final")):
            path = out_dir / f"water_depth_{label}_{name}.tif"
            _write_tif(path, arrays[key], cropped_dem)
            rasters.append(path)
        results[name] = {"arrays": arrays, "stats": stats, "mm_hr": mm_hr}
        view3d = view_from_domain(dom, sim["snapshots"], mm_hr, name, t_rain, streams_utm)

    return {"scenarios": results, "rasters": rasters, "notes": notes, "warnings": warnings,
            "view3d": view3d, "streams_included": bool(stream_mask.any()), "flat": flat,
            "duration_min": float(rain_duration_min)}
