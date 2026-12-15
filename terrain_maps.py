"""
DEM, slope and aspect maps for a village/AOI boundary KML, drawn over a Google
satellite basemap.

Usage:
    export OPENTOPOGRAPHY_API_KEY="your_key_here"        # Linux / macOS
    setx OPENTOPOGRAPHY_API_KEY "your_key_here"          # Windows (reopen terminal)

    python terrain_maps.py --kml "/path/to/Village Boundary.kml" --spring-name "Dhara 1"
    python test.py --kml boundary.kml --no-basemap
    python test.py --kml boundary.kml --interval 10         # 10 m contours on the slope map
    python test.py --kml boundary.kml --zoom 17 --buffer 300 --output-dir ./out

    # drainage network + artificial-rain velocity maps (on by default)
    python terrain_maps.py --kml boundary.kml --rain-min 20 --rain-max 120
    python terrain_maps.py --kml boundary.kml --stream-threshold-ha 2 --runoff-coef 0.6
    python terrain_maps.py --kml boundary.kml --no-hydrology

    # surface-water simulation (waterlogging / runoff flow / 3D) is on by default
    python terrain_maps.py --kml boundary.kml --rain-min 20 --rain-max 100 --rain-duration-min 90
    python terrain_maps.py --kml boundary.kml --runoff-coef 1      # saturated soil, worst case

    # use your own DEM(s): files and/or folders; best match for the boundary is picked
    python terrain_maps.py --kml boundary.kml --local-dem ./dems/ other_tile.tif
"""

import argparse
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import fiona
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import mercantile
import numpy as np
import rasterio
import requests
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from osgeo import gdal
from PIL import Image
from rasterio.enums import Resampling
from rasterio.mask import mask
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

import hydrology
import local_dem
import runoff_sim
import water3d

warnings.filterwarnings("ignore")
fiona.drvsupport.supported_drivers["KML"] = "rw"
gdal.UseExceptions()

API_KEY_ENV = "OPENTOPOGRAPHY_API_KEY"
GOOGLE_SAT_URL = "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


# ---------------------------------------------------------------------------
# DEM download / processing
# ---------------------------------------------------------------------------
def download_dem(bounds, api_key, dem_type="SRTMGL1", output="dem.tif", log=print):
    west, south, east, north = bounds
    url = "https://portal.opentopography.org/API/globaldem"
    params = {
        "demtype": dem_type, "south": south, "north": north,
        "west": west, "east": east, "outputFormat": "GTiff", "API_Key": api_key,
    }

    response = requests.get(url, params=params, timeout=(15, 120))

    # Validation: check that the response is actually a TIFF file
    if response.status_code == 200 and response.content[:4] in [b"II\x2a\x00", b"MM\x00\x2a"]:
        with open(output, "wb") as f:
            f.write(response.content)
        log(f"✅ Downloaded {dem_type} to {Path(output).name}")
        return output

    # Never include the request URL in messages (it contains the API key)
    if response.status_code in (401, 403):
        reason = "OpenTopography rejected the API key (check it is correct and active)."
    elif response.status_code == 429:
        reason = "OpenTopography rate limit reached. Wait a while and try again."
    elif len(response.text) < 200:
        reason = response.text.strip()
    else:
        reason = "HTML error page (rate limit or auth issue)"
    raise RuntimeError(f"DEM download failed (HTTP {response.status_code}): {reason}")


def upscale_dem(input_path, subdivide_factor=5, output_path="upscaled_dem.tif", log=print):
    """Memory-efficient upscaling using Rasterio's internal resampling."""
    log(f"🚀 Resampling DEM by factor {subdivide_factor}...")
    with rasterio.open(input_path) as src:
        new_height = int(src.height * subdivide_factor)
        new_width = int(src.width * subdivide_factor)

        new_transform = src.transform * src.transform.scale(
            (src.width / new_width),
            (src.height / new_height),
        )

        profile = src.profile.copy()
        profile.update({
            "transform": new_transform,
            "height": new_height,
            "width": new_width,
            "nodata": src.nodata if src.nodata is not None else -9999,
        })

        data = src.read(
            out_shape=(src.count, new_height, new_width),
            resampling=Resampling.bilinear,
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data)

    log("✅ Upscale complete")
    return output_path


def calculate_slope_aspect(dem_file, gdf, slope_file="slope.tif", aspect_file="aspect.tif"):
    avg_lat = gdf.geometry.centroid.y.mean()
    dynamic_scale = 111320 * np.cos(np.radians(avg_lat))
    gdal.DEMProcessing(str(slope_file), str(dem_file), "slope",
                       slopeFormat="percent", scale=dynamic_scale, computeEdges=True)
    gdal.DEMProcessing(str(aspect_file), str(dem_file), "aspect", computeEdges=True)
    return slope_file, aspect_file


# ---------------------------------------------------------------------------
# Google satellite basemap
# ---------------------------------------------------------------------------
def _fetch_tile(tile):
    """Download one tile; returns (tile, RGBA image) or (tile, None) on failure."""
    url = GOOGLE_SAT_URL.format(x=tile.x, y=tile.y, z=tile.z)
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
        r.raise_for_status()
        return tile, Image.open(BytesIO(r.content)).convert("RGBA")
    except Exception:
        return tile, None


def download_google_basemap(bounds_wgs84, zoom=18, max_tiles=1200, workers=8, log=print):
    """Download and stitch Google satellite tiles covering bounds (west, south, east, north).

    Returns (rgba_array[H, W, 4], transform, crs) in EPSG:3857, or None on failure.
    The zoom is lowered automatically if the area would need more than max_tiles tiles.
    """
    west, south, east, north = bounds_wgs84
    tiles = list(mercantile.tiles(west, south, east, north, zoom))
    while len(tiles) > max_tiles and zoom > 10:
        zoom -= 1
        tiles = list(mercantile.tiles(west, south, east, north, zoom))
    log(f"🛰️ Downloading {len(tiles)} Google satellite tiles at zoom {zoom}...")

    min_x, max_x = min(t.x for t in tiles), max(t.x for t in tiles)
    min_y, max_y = min(t.y for t in tiles), max(t.y for t in tiles)
    size = 256
    canvas_w = (max_x - min_x + 1) * size
    canvas_h = (max_y - min_y + 1) * size
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tile, img in pool.map(_fetch_tile, tiles):
            if img is not None:
                canvas.paste(img, ((tile.x - min_x) * size, (tile.y - min_y) * size))
                n_ok += 1
    if n_ok == 0:
        log("⚠️ No basemap tiles could be downloaded.")
        return None
    if n_ok < len(tiles):
        log(f"⚠️ {len(tiles) - n_ok}/{len(tiles)} tiles failed and were left transparent.")

    ul = mercantile.xy_bounds(min_x, min_y, zoom)
    lr = mercantile.xy_bounds(max_x, max_y, zoom)
    transform = from_bounds(ul.left, lr.bottom, lr.right, ul.top, canvas_w, canvas_h)
    log("✅ Basemap ready.")
    return np.array(canvas), transform, "EPSG:3857"


def basemap_to_crs(basemap, target_crs):
    """Reproject the stitched mosaic to target_crs. Returns (RGBA image, [left, right, bottom, top])."""
    rgba, src_transform, src_crs = basemap
    h, w = rgba.shape[:2]
    src_bounds = array_bounds(h, w, src_transform)  # west, south, east, north
    dst_transform, dw, dh = calculate_default_transform(src_crs, target_crs, w, h, *src_bounds)

    out = np.zeros((dh, dw, 4), dtype=np.uint8)
    for i in range(4):
        band = np.zeros((dh, dw), dtype=np.uint8)
        reproject(
            source=np.ascontiguousarray(rgba[:, :, i]), destination=band,
            src_transform=src_transform, src_crs=src_crs,
            dst_transform=dst_transform, dst_crs=target_crs,
            resampling=Resampling.bilinear,
        )
        out[:, :, i] = band
    left, bottom, right, top = array_bounds(dh, dw, dst_transform)
    return out, [left, right, bottom, top]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _read_masked(src):
    data = src.read(1).astype("float64")
    if src.nodata is not None:
        data = np.ma.masked_equal(data, src.nodata)
    return np.ma.masked_invalid(data)


def _finish_axes(ax, gdf, extent, title, has_basemap, source_note="", dem_source="OpenTopography"):
    """Shared map furniture: title, lat/lon labels, boundary outline, north arrow,
    source note and an automatic scale bar."""
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    for axis in (ax.xaxis, ax.yaxis):
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        axis.set_major_formatter(fmt)

    gdf.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=1.5, zorder=5)

    # Keep the view on the DEM area (the basemap mosaic is slightly larger)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    # 1. North direction indicator
    ax.text(0.95, 0.95, "N", transform=ax.transAxes, ha="center", weight="bold", fontsize=12)
    ax.annotate("", xy=(0.95, 0.93), xytext=(0.95, 0.85),
                arrowprops=dict(arrowstyle="->"), xycoords="axes fraction",
                textcoords="axes fraction")

    # 2. Map source
    source = f"Source: {dem_source}"
    if has_basemap:
        source += " | Basemap: Google Satellite"
    if source_note:
        source += " | " + source_note
    ax.text(0.98, 0.01, source, transform=ax.transAxes, ha="right", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1.5))

    # 3. Automatic dynamic scale bar
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    avg_lat = (y_min + y_max) / 2
    width_m = (x_max - x_min) * (111320 * np.cos(np.radians(avg_lat)))

    if width_m > 20000: scale_len, scale_lbl = 10000, "10 km"
    elif width_m > 5000: scale_len, scale_lbl = 2000, "2 km"
    elif width_m > 2000: scale_len, scale_lbl = 1000, "1 km"
    elif width_m > 1000: scale_len, scale_lbl = 500, "500 m"
    else: scale_len, scale_lbl = 100, "100 m"

    scale_ratio = scale_len / width_m
    ax.plot([0.05, 0.05 + scale_ratio], [0.05, 0.05], transform=ax.transAxes,
            color="black", linewidth=3)
    ax.text(0.05 + (scale_ratio / 2), 0.07, scale_lbl, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=9, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1.5))


def create_visualizations(dem_path, slope_path, aspect_path, gdf,
                          output_dir=Path("."), basemap=None, show=False, interval=5.0,
                          spring_name="", log=print, dem_source="OpenTopography"):
    """Plots with Lat/Long, colorbars, dynamic scale bar, optional Google satellite basemap,
    and elevation contours (every `interval` metres) on the slope map."""
    log(f"🖼️ Generating visualization plots (slope map with {interval:g} m contours)...")
    suffix = f" - {spring_name}" if spring_name else ""
    output_dir = Path(output_dir)
    layers = [
        (dem_path, "Elevation (m)", "terrain", "dem_plot.png", f"DEM{suffix}", None, None, False),
        (slope_path, "Slope (%)", "RdYlGn_r", "slope_plot.png",
         f"Slope Analysis with {interval:g} m Contours{suffix}", 0, 100, True),
        (aspect_path, "Aspect (°)", "twilight", "aspect_plot.png", f"Aspect Analysis{suffix}", 0, 360, False),
    ]

    # Elevation grid + contour levels from the cropped DEM
    with rasterio.open(dem_path) as dem_src:
        elev = _read_masked(dem_src)
    n_levels = (float(elev.max()) - float(elev.min())) / interval
    if n_levels > 400:
        raise ValueError(
            f"Contour interval {interval:g} m would draw about {int(n_levels)} lines over "
            f"{float(elev.max()) - float(elev.min()):.0f} m of relief. Use a larger interval.")
    levels = np.arange(np.floor(elev.min() / interval) * interval,
                       elev.max() + interval, interval)
    contour_grid = np.flipud(elev)  # contour() draws with origin at the bottom

    # Reproject the basemap once; all layers share the same CRS
    base_img = base_extent = None
    if basemap is not None:
        with rasterio.open(dem_path) as ref:
            base_img, base_extent = basemap_to_crs(basemap, ref.crs)

    for path, cbar_label, cmap, save_name, title, vmin, vmax, draw_contours in layers:
        with rasterio.open(path) as src:
            data = _read_masked(src)
            extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

            fig, ax = plt.subplots(figsize=(10, 8))

            if base_img is not None:
                ax.imshow(base_img, extent=base_extent, zorder=0)
            alpha = 0.6 if base_img is not None else 1.0
            im = ax.imshow(data, cmap=cmap, extent=extent, vmin=vmin, vmax=vmax,
                           alpha=alpha, zorder=1)

            cbar = fig.colorbar(im, ax=ax, shrink=0.7)
            cbar.set_label(cbar_label)

            if draw_contours:
                cs = ax.contour(contour_grid, levels=levels, extent=extent, colors="black",
                                linewidths=0.5, alpha=0.8, zorder=2)
                ax.clabel(cs, inline=True, fontsize=7, fmt="%1.0f m")

            _finish_axes(ax, gdf, extent, title, has_basemap=base_img is not None,
                         dem_source=dem_source)

            out_file = output_dir / save_name
            plt.savefig(out_file, dpi=300, bbox_inches="tight")
            if show:
                plt.show()
            plt.close(fig)
            log(f"Saved {out_file.name}")

    return "Plots Saved"


# Strahler order -> (label, colour, line width). Orders >= 4 share the last style.
STREAM_STYLE = {
    1: ("1st order", "#00e5ff", 1.0),
    2: ("2nd order", "#2962ff", 1.8),
    3: ("3rd order", "#d500f9", 2.6),
    4: ("4th order +", "#ff1744", 3.4),
}


def _iter_lines(geom):
    """Yield (N, 2) coordinate arrays from any (multi)line geometry."""
    if geom.is_empty:
        return
    if hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_lines(g)
    elif geom.geom_type == "LineString":
        yield np.asarray(geom.coords)[:, :2]


def _draw_base(ax, base_img, base_extent, elev, extent, px_x, px_y):
    """Satellite basemap if available, otherwise a grey hillshade of the DEM."""
    if base_img is not None:
        ax.imshow(base_img, extent=base_extent, zorder=0)
        return
    lat = (extent[2] + extent[3]) / 2
    dx = px_x * 111320 * np.cos(np.radians(lat))
    dy = px_y * 110540
    filled = elev.filled(float(elev.mean()))
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, vert_exag=2, dx=dx, dy=dy)
    ax.imshow(np.ma.masked_where(np.ma.getmaskarray(elev), shade), cmap="gray",
              vmin=0, vmax=1, extent=extent, zorder=0)


def _draw_streams(ax, streams, width_scale=1.0, zorder=3):
    """Draw Strahler-coloured streams with a white halo. Returns legend handles."""
    handles = []
    if streams is None or len(streams) == 0:
        return handles
    for key in sorted(set(min(int(o), 4) for o in streams["order"])):
        label, colour, lw = STREAM_STYLE[key]
        lw *= width_scale
        segs = []
        for _, row in streams.iterrows():
            if min(int(row["order"]), 4) == key:
                segs.extend(_iter_lines(row.geometry))
        if segs:
            ax.add_collection(LineCollection(
                segs, colors=colour, linewidths=lw, zorder=zorder,
                path_effects=[pe.withStroke(linewidth=lw + 1.6, foreground="white")]))
            handles.append(Line2D([0], [0], color=colour, lw=lw + 0.5, label=label))
    return handles


def create_hydrology_plots(dem_path, streams, velocity, rain, gdf, output_dir=Path("."),
                           basemap=None, show=False, spring_name="", log=print,
                           dem_source="OpenTopography"):
    """Drainage map (Strahler orders) and one flow-velocity map per rainfall scenario.

    velocity : {scenario name: velocity GeoTIFF on the cropped DEM grid}
    rain     : {scenario name: rainfall intensity in mm/hr}
    Returns the list of PNG paths written.
    """
    suffix = f" - {spring_name}" if spring_name else ""
    output_dir = Path(output_dir)
    written = []

    with rasterio.open(dem_path) as src:
        elev = _read_masked(src)
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        ref_crs = src.crs
        px_x, px_y = abs(src.transform.a), abs(src.transform.e)

    base_img = base_extent = None
    if basemap is not None:
        base_img, base_extent = basemap_to_crs(basemap, ref_crs)
    has_base = base_img is not None

    # ---------------- drainage map ----------------
    if len(streams) == 0:
        log("ℹ️ No streams reached the threshold, so no drainage map was drawn "
            "(see the surface runoff / waterlogging maps instead).")
    else:
        log("🖼️ Generating drainage map (Strahler stream orders)...")
        fig, ax = plt.subplots(figsize=(10, 8))
        _draw_base(ax, base_img, base_extent, elev, extent, px_x, px_y)
        handles = _draw_streams(ax, streams)
        if handles:
            ax.legend(handles=handles, title="Strahler order", loc="lower right",
                      bbox_to_anchor=(0.99, 0.07), framealpha=0.85, fontsize=8, title_fontsize=9)
        _finish_axes(ax, gdf, extent, f"Drainage Network{suffix}", has_basemap=has_base,
                     source_note="Streams: pysheds D8", dem_source=dem_source)
        out_file = output_dir / "drainage_plot.png"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        written.append(out_file)
        log(f"Saved {out_file.name}")

    # ---------------- velocity maps ----------------
    arrays = {}
    for name, path in velocity.items():
        with rasterio.open(path) as vs:
            arrays[name] = _read_masked(vs)
    # one shared colour scale so the min and max scenarios are directly comparable
    pooled = np.concatenate([a.compressed() for a in arrays.values() if a.count()] or [np.array([1.0])])
    vmax = float(np.percentile(pooled, 99.9)) if pooled.size else 1.0
    vmax = max(vmax, 0.05)

    for name, data in arrays.items():
        log(f"🖼️ Generating flow-velocity map ({name} rainfall)...")
        fig, ax = plt.subplots(figsize=(10, 8))
        _draw_base(ax, base_img, base_extent, elev, extent, px_x, px_y)
        im = ax.imshow(data, cmap="turbo", norm=PowerNorm(gamma=0.5, vmin=0, vmax=vmax),
                       extent=extent, alpha=0.75 if has_base else 0.9, zorder=1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.7, extend="max")
        cbar.set_label("Flow velocity (m/s)")
        _finish_axes(ax, gdf, extent,
                     f"Flow Velocity, {rain[name]:g} mm/hr rainfall ({name}){suffix}",
                     has_basemap=has_base, source_note="Rain simulation: pysheds + Manning",
                     dem_source=dem_source)
        out_file = output_dir / f"velocity_{name}_plot.png"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        written.append(out_file)
        log(f"Saved {out_file.name}")
    return written


def create_runoff_plots(dem_path, streams, sim, gdf, output_dir=Path("."), basemap=None,
                        show=False, spring_name="", log=print, dem_source="OpenTopography"):
    """Waterlogging map (peak depth + areas still wet after drain-down) and runoff-flow map
    (flow speed + direction at the end of the rain) for each rainfall scenario."""
    import runoff_sim
    suffix = f" - {spring_name}" if spring_name else ""
    output_dir = Path(output_dir)
    written = []
    scenarios = sim["scenarios"]

    with rasterio.open(dem_path) as src:
        elev = _read_masked(src)
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        ref_crs = src.crs
        px_x, px_y = abs(src.transform.a), abs(src.transform.e)
    base_img = base_extent = None
    if basemap is not None:
        base_img, base_extent = basemap_to_crs(basemap, ref_crs)
    has_base = base_img is not None
    dur = sim["duration_min"]
    wl = runoff_sim.WATERLOG_DEPTH
    vis = runoff_sim.VISIBLE_DEPTH

    # shared colour scales so min and max rainfall maps are comparable
    def _pool(key, floor):
        vals = [a["arrays"][key][np.isfinite(a["arrays"][key]) & (a["arrays"][key] > floor)]
                for a in scenarios.values()]
        vals = np.concatenate(vals) if vals else np.array([])
        return vals
    dpool, spool = _pool("hmax", vis), _pool("speed", 0.0)
    dmax = max(float(np.percentile(dpool, 99.5)) if dpool.size else 0.1, 0.05)
    smax = max(float(np.percentile(spool, 99)) if spool.size else 0.1, 0.02)

    mode_txt = "streams included" if sim["streams_included"] else "no streams found: open-ground runoff"

    for name, res in scenarios.items():
        a, st = res["arrays"], res["stats"]
        rain_txt = f"{res['mm_hr']:g} mm/hr for {dur:g} min ({name})"

        # ---------- waterlogging map ----------
        log(f"🖼️ Generating waterlogging map ({name} rainfall)...")
        fig, ax = plt.subplots(figsize=(10, 8))
        _draw_base(ax, base_img, base_extent, elev, extent, px_x, px_y)
        depth = np.ma.masked_where(~np.isfinite(a["hmax"]) | (a["hmax"] < vis), a["hmax"])
        im = ax.imshow(depth, cmap="YlGnBu", norm=PowerNorm(gamma=0.5, vmin=0, vmax=dmax),
                       extent=extent, alpha=0.85, zorder=1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.7, extend="max")
        cbar.set_label("Maximum water depth (m)")
        handles = []
        fin = np.nan_to_num(a["hfinal"], nan=0.0)
        if (fin >= wl).any():
            ax.contour(np.flipud(fin), levels=[wl], extent=extent, colors="#ff1744",
                       linewidths=1.4, zorder=4)
            handles.append(Line2D([0], [0], color="#ff1744", lw=1.6,
                                  label=f"Still >= {wl * 100:.0f} cm deep after drain-down"))
        handles += _draw_streams(ax, streams, width_scale=0.7, zorder=3)
        if handles:
            ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.07),
                      framealpha=0.85, fontsize=8)
        ax.text(0.02, 0.97,
                f"Flooded (>= 10 cm at peak): {st['flood_ha']:.1f} ha ({st['flood_pct']:.0f}%)\n"
                f"Waterlogged after drain-down: {st['waterlog_ha']:.1f} ha ({st['waterlog_pct']:.0f}%)\n"
                f"Deepest: {st['max_depth']:.2f} m",
                transform=ax.transAxes, va="top", fontsize=8.5, zorder=6,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3))
        _finish_axes(ax, gdf, extent, f"Waterlogging: {rain_txt}{suffix}", has_basemap=has_base,
                     source_note="Rain simulation: 2D shallow water", dem_source=dem_source)
        out_file = output_dir / f"waterlogging_{name}_plot.png"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        written.append(out_file)
        log(f"Saved {out_file.name}")

        # ---------- runoff flow map ----------
        log(f"🖼️ Generating surface runoff flow map ({name} rainfall)...")
        fig, ax = plt.subplots(figsize=(10, 8))
        _draw_base(ax, base_img, base_extent, elev, extent, px_x, px_y)
        speed = np.ma.masked_invalid(a["speed"])
        im = ax.imshow(speed, cmap="turbo", norm=PowerNorm(gamma=0.5, vmin=0, vmax=smax),
                       extent=extent, alpha=0.75 if has_base else 0.9, zorder=1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.7, extend="max")
        cbar.set_label("Flow speed at end of rain (m/s)")

        rows, cols = speed.shape
        step = max(1, int(round(max(rows, cols) / 26)))
        rr, cc = np.mgrid[step // 2:rows:step, step // 2:cols:step]
        lon = extent[0] + (cc + 0.5) / cols * (extent[1] - extent[0])
        lat = extent[3] - (rr + 0.5) / rows * (extent[3] - extent[2])
        u, v, sp = a["vx"][rr, cc], a["vy"][rr, cc], a["speed"][rr, cc]
        ok = np.isfinite(sp) & (sp > 1e-4) & np.isfinite(u) & np.isfinite(v)
        mag = np.where(ok, np.hypot(u, v), 1.0)
        ax.quiver(lon[ok], lat[ok], (u / mag)[ok], (v / mag)[ok], color="white",
                  edgecolor="black", linewidth=0.35, scale=62, scale_units="width", width=0.0032,
                  pivot="mid", zorder=4)
        handles = _draw_streams(ax, streams, width_scale=0.7, zorder=3)
        if handles:
            ax.legend(handles=handles, title="Streams", loc="lower right",
                      bbox_to_anchor=(0.99, 0.07), framealpha=0.85, fontsize=8, title_fontsize=9)
        ax.text(0.02, 0.97, f"Arrows show flow direction ({mode_txt})", transform=ax.transAxes,
                va="top", fontsize=8.5, zorder=6,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3))
        _finish_axes(ax, gdf, extent, f"Surface Runoff Flow: {rain_txt}{suffix}",
                     has_basemap=has_base, source_note="Rain simulation: 2D shallow water",
                     dem_source=dem_source)
        out_file = output_dir / f"runoff_flow_{name}_plot.png"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        written.append(out_file)
        log(f"Saved {out_file.name}")
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Download a DEM for a KML boundary and generate DEM, slope and aspect maps "
                    "over a Google satellite basemap.")
    parser.add_argument("--kml", required=True, type=Path, help="Input boundary KML file")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Folder for all outputs (default: current directory)")
    parser.add_argument("--interval", type=float, default=5.0,
                        help="Contour interval in metres on the slope map (default 5)")
    parser.add_argument("--buffer", type=float, default=200,
                        help="Buffer in metres around the boundary for the DEM download (default 200)")
    parser.add_argument("--dem-type", default="SRTMGL1",
                        help="OpenTopography DEM type, e.g. SRTMGL1, COP30 (default SRTMGL1)")
    parser.add_argument("--subdivide", type=int, default=5,
                        help="DEM upscale factor (default 5)")
    parser.add_argument("--zoom", type=int, default=18,
                        help="Google satellite zoom level (default 18; auto-lowered for large areas)")
    parser.add_argument("--spring-name", default="", help="Spring/site name added to map titles")
    parser.add_argument("--local-dem", nargs="+", type=Path, default=None, metavar="PATH",
                        help="Use local DEM file(s) and/or folder(s) (GeoTIFF, IMG, HGT) instead of "
                             "downloading. The best one for the boundary is chosen automatically; "
                             "no API key needed.")
    parser.add_argument("--no-basemap", action="store_true",
                        help="Skip the Google satellite basemap")
    parser.add_argument("--show", action="store_true", help="Also open each plot in a window")

    hyd = parser.add_argument_group("drainage & rainfall simulation")
    hyd.add_argument("--rain-min", type=float, default=10.0,
                     help="Minimum rainfall intensity in mm/hr (default 10)")
    hyd.add_argument("--rain-max", type=float, default=100.0,
                     help="Maximum rainfall intensity in mm/hr (default 100)")
    hyd.add_argument("--stream-threshold-ha", type=float, default=5.0,
                     help="Upslope area (hectares) needed to start a stream (default 5). "
                          "Lower it to get more stream orders.")
    hyd.add_argument("--runoff-coef", type=float, default=0.5,
                     help="Runoff coefficient C, 0-1: fraction of rain that runs off (default 0.5)")
    hyd.add_argument("--manning-overland", type=float, default=0.15,
                     help="Manning n for hillslope sheet flow (default 0.15)")
    hyd.add_argument("--manning-channel", type=float, default=0.05,
                     help="Manning n for stream channels (default 0.05)")
    hyd.add_argument("--no-hydrology", action="store_true",
                     help="Skip the drainage network and velocity maps")
    hyd.add_argument("--rain-duration-min", type=float, default=60.0,
                     help="Rain duration in minutes for the surface-water simulation (default 60); "
                          "the model then runs the same time again with no rain (drain-down)")
    hyd.add_argument("--no-simulation", action="store_true",
                     help="Skip the surface-water simulation (waterlogging and runoff flow maps)")
    hyd.add_argument("--no-3d", action="store_true",
                     help="Skip the 3D model (terrain_3d.html / .png)")
    args = parser.parse_args(argv)

    args.kml = args.kml.expanduser().resolve()
    if not args.kml.is_file():
        parser.error(f"KML file does not exist: {args.kml}")
    if args.kml.suffix.lower() != ".kml":
        parser.error("--kml must point to a .kml file")
    if args.interval <= 0:
        parser.error("--interval must be greater than 0")
    try:
        _validate_hydrology(args.rain_min, args.rain_max, args.stream_threshold_ha,
                            args.runoff_coef, args.manning_overland, args.manning_channel)
    except ValueError as exc:
        parser.error(str(exc))
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def _validate_hydrology(rain_min, rain_max, stream_threshold_ha, runoff_coef,
                        manning_overland, manning_channel):
    if rain_min <= 0 or rain_max <= 0:
        raise ValueError("Rainfall intensity must be greater than 0 mm/hr.")
    if rain_min > rain_max:
        raise ValueError("Minimum rainfall cannot be larger than maximum rainfall.")
    if stream_threshold_ha <= 0:
        raise ValueError("Stream threshold must be greater than 0 ha.")
    if not (0 < runoff_coef <= 1):
        raise ValueError("Runoff coefficient must be between 0 and 1.")
    if manning_overland <= 0 or manning_channel <= 0:
        raise ValueError("Manning roughness values must be greater than 0.")


MAX_EXTENT_DEG = 0.3  # ~33 km per side; guards against runaway memory use


def run_pipeline(kml, output_dir, api_key, spring_name="", interval=5.0, buffer=200.0,
                 dem_type="SRTMGL1", subdivide=5, zoom=18, use_basemap=True,
                 show=False, log=print, progress=None,
                 run_hydrology=True, rain_min=10.0, rain_max=100.0,
                 stream_threshold_ha=5.0, runoff_coef=0.5,
                 manning_overland=0.15, manning_channel=0.05, local_dems=None,
                 run_simulation=True, rain_duration_min=60.0, view3d=True):
    """Full workflow. Returns a dict of output file paths (plus a "warnings" list).
    Raises on failure of the core terrain maps; a failure in the drainage/velocity
    step is reported in "warnings" so the terrain maps are still delivered."""
    progress = progress or (lambda pct: None)
    local_dems = list(local_dems) if local_dems else []
    if not api_key and not local_dems:
        raise ValueError("An OpenTopography API key is required (or provide local DEM files).")
    if interval <= 0:
        raise ValueError("Contour interval must be greater than 0.")
    if buffer < 0:
        raise ValueError("Buffer cannot be negative.")
    if subdivide < 1:
        raise ValueError("Upscale factor must be at least 1.")
    if run_hydrology or run_simulation:
        _validate_hydrology(rain_min, rain_max, stream_threshold_ha, runoff_coef,
                            manning_overland, manning_channel)
    if run_simulation and not (1 <= rain_duration_min <= 720):
        raise ValueError("Rain duration must be between 1 and 720 minutes.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    progress(3)
    gdf = gpd.read_file(kml, driver="KML")
    if gdf.empty:
        raise ValueError("The KML contains no features.")
    if not gdf.geom_type.isin(["Polygon", "MultiPolygon"]).any():
        raise ValueError("The KML must contain a polygon boundary (found only points/lines).")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs("EPSG:4326")

    # Download with buffer
    gdf_buffered = gdf.to_crs(gdf.estimate_utm_crs()).buffer(buffer).to_crs("EPSG:4326")
    w, s, e, n = gdf_buffered.total_bounds
    if (e - w) > MAX_EXTENT_DEG or (n - s) > MAX_EXTENT_DEG:
        raise ValueError(f"Area is too large (limit about {MAX_EXTENT_DEG}° ≈ 33 km per side "
                         f"including buffer). Use a smaller boundary or buffer.")
    log("📍 Boundary loaded.")

    progress(8)
    notes, warnings_out = [], []
    dem_source = "OpenTopography"
    dem_res_m = 90.0 if dem_type in ("SRTMGL3", "COP90") else 30.0
    if local_dems:
        sel = local_dem.choose_dem(local_dems, gdf, gdf_buffered, log=log)
        raw_dem = local_dem.prepare_dem(sel["files"], gdf_buffered.total_bounds, sel["res_m"],
                                        out / "dem.tif", log=log)
        dem_source = f"Local DEM ({sel['label']})"
        dem_res_m = sel["res_m"]
        notes.append(sel["description"])
        warnings_out += sel["warnings"]
        if sel["res_m"] < 15 and subdivide > 1:
            log(f"ℹ️ Local DEM is already fine ({sel['res_m']:.1f} m); upscale factor set to 1.")
            notes.append("Upscaling was skipped because the local DEM is already fine resolution.")
            subdivide = 1
    else:
        raw_dem = download_dem(gdf_buffered.total_bounds, api_key, dem_type=dem_type,
                               output=str(out / "dem.tif"), log=log)

    # 1. Upscale the whole tile subset first
    progress(25)
    high_res_dem = upscale_dem(raw_dem, subdivide_factor=subdivide,
                               output_path=str(out / "upscaled_dem.tif"), log=log)

    # 2. Mask/clip to the exact KML boundary
    progress(40)
    cropped_dem = out / "cropped_dem.tif"
    with rasterio.open(high_res_dem) as src:
        out_img, out_trans = mask(src, gdf.geometry, crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "height": out_img.shape[1],
            "width": out_img.shape[2],
            "transform": out_trans,
        })
        with rasterio.open(cropped_dem, "w", **out_meta) as dest:
            dest.write(out_img)
        crop_bounds = transform_bounds(src.crs, "EPSG:4326", *rasterio.transform.array_bounds(
            out_img.shape[1], out_img.shape[2], out_trans))
    log("✂️ DEM clipped to boundary.")

    # 3. Google satellite basemap covering the cropped area (+2% margin)
    progress(50)
    basemap = None
    if use_basemap:
        bw, bs, be, bn = crop_bounds
        pad_x, pad_y = (be - bw) * 0.02, (bn - bs) * 0.02
        try:
            basemap = download_google_basemap((bw - pad_x, bs - pad_y, be + pad_x, bn + pad_y),
                                              zoom=zoom, log=log)
        except Exception as exc:
            log(f"⚠️ Basemap failed ({exc}); continuing without it.")

    # 4. Terrain products + plots
    progress(72)
    slope, aspect = calculate_slope_aspect(cropped_dem, gdf,
                                           slope_file=out / "slope.tif",
                                           aspect_file=out / "aspect.tif")
    progress(78)
    create_visualizations(cropped_dem, slope, aspect, gdf,
                          output_dir=out, basemap=basemap, show=show,
                          interval=interval, spring_name=spring_name, log=log,
                          dem_source=dem_source)
    maps = [out / "dem_plot.png", out / "slope_plot.png", out / "aspect_plot.png"]
    rasters = [cropped_dem, Path(slope), Path(aspect)]

    # 5. Drainage network + steady-state velocity (pysheds D8). Independent of the simulation below:
    #    on flat ground this step may find nothing (or fail), and the simulation still runs.
    scenarios = {"min": float(rain_min)}
    if rain_max > rain_min:
        scenarios["max"] = float(rain_max)
    hyd = None
    if run_hydrology:
        progress(80)
        try:
            hyd = hydrology.run_hydrology(
                high_res_dem, cropped_dem, gdf, out, scenarios,
                stream_threshold_ha=stream_threshold_ha, runoff_coef=runoff_coef,
                manning_overland=manning_overland, manning_channel=manning_channel,
                log=log, progress=progress, buffered=gdf_buffered)
            progress(93)
            maps += create_hydrology_plots(
                cropped_dem, hyd["streams"], hyd["velocity"], scenarios, gdf,
                output_dir=out, basemap=basemap, show=show, spring_name=spring_name, log=log,
                dem_source=dem_source)
            rasters += list(hyd["velocity"].values()) + list(hyd["vectors"])
            if len(hyd["streams"]) == 0:
                warnings_out.append(
                    "No streams were found inside the boundary at this threshold (flat terrain or "
                    "small catchment). Water movement is shown by the surface runoff simulation "
                    "instead.")
        except Exception as exc:  # noqa: BLE001 - keep the terrain maps even if this fails
            msg = f"Drainage/velocity step failed: {exc}"
            log(f"⚠️ {msg}")
            warnings_out.append(msg)
            hyd = None

    # 6. Surface-water (rain-on-grid) simulation: runoff flow, waterlogging.
    #    Streams from step 5 are included as channels when they exist.
    streams_3d = (hyd or {}).get("streams_3d")
    view = None
    if run_simulation:
        progress(94)
        try:
            sim = runoff_sim.run_surface_simulation(
                high_res_dem, cropped_dem, gdf, out, scenarios,
                rain_duration_min=rain_duration_min, runoff_coef=runoff_coef,
                manning_overland=manning_overland, manning_channel=manning_channel,
                stream_grid=(hyd or {}).get("stream_grid"), coarse_dem=dem_res_m >= 15,
                log=log, progress=lambda f: progress(94 + int(3 * f)),
                buffered=gdf_buffered, streams_utm=streams_3d)
            notes += sim["notes"]
            warnings_out += sim["warnings"]
            view = sim["view3d"]
            progress(97)
            maps += create_runoff_plots(
                cropped_dem, (hyd or {}).get("streams"), sim, gdf, output_dir=out,
                basemap=basemap, show=show, spring_name=spring_name, log=log,
                dem_source=dem_source)
            rasters += sim["rasters"]
        except Exception as exc:  # noqa: BLE001
            msg = f"Surface water simulation failed: {exc}"
            log(f"⚠️ {msg}")
            warnings_out.append(msg)

    # 7. Interactive + static 3D model of the buffered area (with the rain simulation if it ran)
    if view3d:
        try:
            if view is None:  # simulation off or failed: terrain-only model
                dom = runoff_sim.prepare_domain(high_res_dem, gdf, gdf_buffered, None, log=log)
                view = runoff_sim.view_from_domain(dom, streams_utm=streams_3d)
            water3d.make_3d_html(view, out / "terrain_3d.html", spring_name=spring_name,
                                 rain_duration_min=rain_duration_min, log=log)
            rasters.append(out / "terrain_3d.html")
            water3d.make_3d_png(view, out / "terrain_3d.png", spring_name=spring_name,
                                rain_duration_min=rain_duration_min, log=log)
            maps.append(out / "terrain_3d.png")
            if view["snapshots"] and len(scenarios) > 1:
                notes.append("The 3D model shows the maximum-rainfall scenario. Set minimum "
                             "and maximum rainfall equal to view another intensity.")
        except ImportError as exc:
            warnings_out.append(f"3D model skipped: {exc}. Run: pip install plotly")
        except Exception as exc:  # noqa: BLE001
            log(f"⚠️ 3D model failed: {exc}")
            warnings_out.append(f"3D model failed: {exc}")

    progress(100)
    log(f"Done. Outputs in {out}")
    return {"maps": maps, "rasters": rasters, "warnings": warnings_out, "notes": notes}


def main(argv=None):
    args = parse_arguments(argv)
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key and not args.local_dem:
        sys.exit(f"❌ Environment variable {API_KEY_ENV} is not set. "
                 f"Set it first, e.g.  export {API_KEY_ENV}=your_key")
    try:
        result = run_pipeline(
            args.kml, args.output_dir, api_key, spring_name=args.spring_name,
            interval=args.interval, buffer=args.buffer, dem_type=args.dem_type,
            subdivide=args.subdivide, zoom=args.zoom,
            use_basemap=not args.no_basemap, show=args.show,
            run_hydrology=not args.no_hydrology, rain_min=args.rain_min,
            rain_max=args.rain_max, stream_threshold_ha=args.stream_threshold_ha,
            runoff_coef=args.runoff_coef, manning_overland=args.manning_overland,
            manning_channel=args.manning_channel, local_dems=args.local_dem,
            run_simulation=not args.no_simulation, rain_duration_min=args.rain_duration_min,
            view3d=not args.no_3d)
        for note in result["notes"]:
            print(f"ℹ️ {note}")
        for w in result["warnings"]:
            print(f"⚠️ {w}", file=sys.stderr)
    except Exception as exc:
        sys.exit(f"❌ {str(exc).replace(api_key, '***') if api_key else exc}")


if __name__ == "__main__":
    main()
