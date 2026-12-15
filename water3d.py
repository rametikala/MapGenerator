"""
3D terrain model: AOI in colour, buffer zone in grey, KML boundary highlighted, optional rain
simulation and streams on top.

Outputs
    terrain_3d.html : interactive (rotate / zoom / hover). Self-contained (plotly.js embedded).
                      Controls: "Layer" (Elevation / Slope) and "Overlay" (rain water animation,
                      streams). If a rain simulation was run, Play / the slider animate water
                      depth through the rain and the drain-down.
    terrain_3d.png  : static view (peak water depth when a simulation exists).

Drawing conventions
    * Colour = the AOI. Grey = the buffer zone around it (used by the hydrology so water arriving
      from outside the boundary is not lost). The red line is the KML boundary, the gold line the
      outer edge of the buffer; both are draped on the terrain.
    * Water depth is a colour overlay on the terrain, not a raised surface: centimetres of water
      would be invisible next to metres of relief.
    * Flat sites are vertically exaggerated (up to MAX_EXAG) so relief is visible; the factor is
      printed in the title.
"""

import math
from pathlib import Path

import numpy as np
import shapely
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_erosion

MAX_GRID = 140          # max cells along the longest side of the 3D mesh
MAX_EXAG = 100.0
TARGET_Z_RATIO = 0.15   # aim for relief ~ 15 % of the horizontal extent (before the cap)
VISIBLE_DEPTH = 0.005
STREAM_COLOURS = {1: "#00e5ff", 2: "#2979ff", 3: "#d500f9", 4: "#ff1744"}
STREAM_WIDTH = {1: 2, 2: 3, 3: 4, 4: 5}
BUFFER_SCALE = [[0.0, "#6e6e6e"], [1.0, "#d9d9d9"]]


def _block_mean(a, k):
    """Mean over k x k blocks (NaN-aware); trims the remainder on the south/east edges."""
    if k <= 1:
        return a
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    b = a[:h, :w].reshape(h // k, k, w // k, k)
    with np.errstate(all="ignore"):
        return np.nanmean(b, axis=(1, 3))


# ---------------------------------------------------------------------------
# mesh + draped lines
# ---------------------------------------------------------------------------
def _mesh(view):
    """Crop to the buffered area, thin to a plottable mesh, flip to south-up for plotting."""
    z, inside, bufm, res = view["z"], view["inside"], view["buffer_mask"], view["res"]
    tr = view["transform"]
    rows, cols = np.where(bufm | inside)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    k = max(1, int(math.ceil(max(r1 - r0, c1 - c0) / MAX_GRID)))

    def crop(a):
        return a[r0:r1, c0:c1]

    gy, gx = np.gradient(z, res)
    slope = np.hypot(gx, gy) * 100.0
    zc = _block_mean(crop(z).astype(float), k)
    sc = _block_mean(crop(slope).astype(float), k)
    aoi = _block_mean(crop(inside).astype(float), k) > 0.5
    buf = (_block_mean(crop(bufm).astype(float), k) > 0.25) | aoi

    frames = []
    for t, h in view["snapshots"]:
        hc = _block_mean(crop(h).astype(float), k)
        hc = np.where(buf & (hc >= VISIBLE_DEPTH), hc, np.nan).astype("float32")
        frames.append((t, np.flipud(hc)))

    zc, sc, aoi, buf = (np.flipud(a) for a in (zc, sc, aoi, buf))
    ny, nx = zc.shape
    cell = res * k
    x = (np.arange(nx) + 0.5) * cell
    y = (np.arange(ny) + 0.5) * cell
    ox = tr.c + c0 * res                      # UTM easting of the mesh's x = 0
    oy = tr.f - r0 * res - ny * cell          # UTM northing of the mesh's y = 0 (south edge)
    interp = RegularGridInterpolator((y, x), zc, bounds_error=False, fill_value=None)
    return {"x": x, "y": y, "z": zc, "slope": sc, "aoi": aoi, "buf": buf, "frames": frames,
            "cell": cell, "ox": ox, "oy": oy, "interp": interp}


def _draped(geom, m, lift, simplify=None):
    """3D polyline (x, y, z with NaN gaps) of a shapely (multi)line/polygon boundary."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        geom = geom.boundary
    xs, ys, zs = [], [], []
    for part in shapely.get_parts(geom):
        if simplify:
            part = shapely.simplify(part, simplify)
        part = shapely.segmentize(part, m["cell"] * 0.5)
        c = np.asarray(part.coords)[:, :2]
        px, py = c[:, 0] - m["ox"], c[:, 1] - m["oy"]
        pz = m["interp"](np.column_stack([py, px])) + lift
        xs += list(px) + [np.nan]
        ys += list(py) + [np.nan]
        zs += list(pz) + [np.nan]
    if not xs:
        return None
    return np.array(xs), np.array(ys), np.array(zs)


def _layers(view, m, lift):
    """Everything drawn as lines: boundary, buffer outline, streams per order."""
    lines = {"boundary": _draped(view["boundary"], m, lift * 1.5),
             "buffer": _draped(view["buffer_geom"], m, lift * 1.2), "streams": {}}
    sg = view.get("streams_utm")
    if sg is not None and len(sg):
        for _, row in sg.iterrows():
            key = min(int(row["order"]), 4)
            d = _draped(row.geometry, m, lift, simplify=m["cell"] * 0.3)
            if d is not None:
                prev = lines["streams"].get(key)
                lines["streams"][key] = d if prev is None else tuple(
                    np.concatenate([a, b]) for a, b in zip(prev, d))
    return lines


def _exaggeration(zc, x_extent):
    relief = float(np.nanmax(zc) - np.nanmin(zc))
    if relief <= 0:
        return MAX_EXAG, relief
    return float(np.clip(TARGET_Z_RATIO * x_extent / relief, 1.0, MAX_EXAG)), relief


def _title(base, view, exag, rain_duration_min):
    rain = ""
    if view.get("snapshots") and view.get("mm_hr"):
        rain = f" | {view['mm_hr']:g} mm/hr for {rain_duration_min:g} min ({view['name']} rainfall)"
    return f"{base}{rain} | vertical exaggeration x{exag:.0f}"


# ---------------------------------------------------------------------------
# interactive HTML
# ---------------------------------------------------------------------------
def make_3d_html(view, out_html, spring_name="", rain_duration_min=60.0, log=print):
    import plotly.graph_objects as go

    m = _mesh(view)
    x, y, zc, aoi, buf = m["x"], m["y"], m["z"], m["aoi"], m["buf"]
    x_ext, y_ext = float(x[-1] + m["cell"] / 2), float(y[-1] + m["cell"] / 2)
    exag, relief = _exaggeration(zc[buf], x_ext)
    lift = max(0.006 * max(relief, 1e-6), 0.02)
    zmin, zmax = float(np.nanmin(zc[aoi])), float(np.nanmax(zc[aoi]))
    smax = max(float(np.nanpercentile(m["slope"][aoi], 98)), 1.0)
    has_water = len(m["frames"]) > 0

    z_aoi = np.where(aoi, zc, np.nan).astype("float32")
    z_buf = np.where(buf & ~binary_erosion(aoi), zc, np.nan).astype("float32")
    s_aoi = np.where(aoi, m["slope"], np.nan).astype("float32")
    z_all = np.where(buf, zc, np.nan).astype("float32")
    light = dict(ambient=0.55, diffuse=0.9, specular=0.05, roughness=0.9)

    traces = [
        go.Surface(x=x, y=y, z=z_aoi, surfacecolor=z_aoi, colorscale="Earth", cmin=zmin, cmax=zmax,
                   colorbar=dict(title=dict(text="Elevation (m)"), x=1.0, y=0.74, len=0.42,
                                 thickness=14),
                   lighting=light, lightposition=dict(x=-2000, y=3000, z=4000),
                   hovertemplate="Elevation: %{z:.1f} m<extra>Inside boundary</extra>"),
        go.Surface(x=x, y=y, z=z_buf, surfacecolor=z_buf, colorscale=BUFFER_SCALE, cmin=zmin,
                   cmax=zmax, showscale=False, lighting=light,
                   lightposition=dict(x=-2000, y=3000, z=4000),
                   hovertemplate="Elevation: %{z:.1f} m<extra>Buffer zone</extra>"),
    ]
    idx_water = None
    if has_water:
        all_d = np.concatenate([f[1][np.isfinite(f[1])] for f in m["frames"]] + [np.array([0.01])])
        dmax = max(float(np.percentile(all_d, 99.5)), 0.02)
        idx_water = len(traces)
        traces.append(go.Surface(
            x=x, y=y, z=(z_all + np.float32(lift)), surfacecolor=m["frames"][0][1],
            colorscale="Blues", reversescale=True, cmin=0, cmax=dmax, opacity=0.95,
            colorbar=dict(title=dict(text="Water depth (m)"), x=1.0, y=0.26, len=0.42, thickness=14),
            lighting=dict(ambient=0.9, diffuse=0.3),
            hovertemplate="Water depth: %{surfacecolor:.3f} m<extra></extra>"))

    lines = _layers(view, m, lift)
    for key, name, colour, width in (("boundary", "KML boundary", "#ff1744", 8),
                                     ("buffer", "Buffer edge", "#ffd600", 4)):
        d = lines[key]
        if d is not None:
            traces.append(go.Scatter3d(x=d[0], y=d[1], z=d[2], mode="lines", name=name,
                                       line=dict(color=colour, width=width), hoverinfo="name"))
    idx_streams = []
    for key in sorted(lines["streams"]):
        d = lines["streams"][key]
        label = f"Stream order {key}" + ("+" if key == 4 else "")
        idx_streams.append(len(traces))
        traces.append(go.Scatter3d(x=d[0], y=d[1], z=d[2], mode="lines", name=label,
                                   line=dict(color=STREAM_COLOURS[key], width=STREAM_WIDTH[key]),
                                   hoverinfo="name"))

    # ---- controls -------------------------------------------------------------------
    layer_menu = dict(
        type="dropdown", x=0.0, y=1.0, xanchor="left", yanchor="bottom", showactive=True,
        buttons=[
            dict(label="Layer: Elevation", method="restyle", args=[{
                "surfacecolor": [z_aoi], "colorscale": ["Earth"], "cmin": [zmin], "cmax": [zmax],
                "colorbar.title.text": ["Elevation (m)"],
                "hovertemplate": ["Elevation: %{z:.1f} m<extra>Inside boundary</extra>"]}, [0]]),
            dict(label="Layer: Slope (%)", method="restyle", args=[{
                "surfacecolor": [s_aoi], "colorscale": ["YlOrRd"], "cmin": [0], "cmax": [smax],
                "colorbar.title.text": ["Slope (%)"],
                "hovertemplate": ["Slope: %{surfacecolor:.1f} %<extra>Inside boundary</extra>"]}, [0]]),
        ])
    overlay_targets = ([idx_water] if has_water else []) + idx_streams
    menus = [layer_menu]
    if overlay_targets:
        def vis(water, streams):
            v = ([water] if has_water else []) + [streams] * len(idx_streams)
            return dict(method="restyle", args=[{"visible": v}, overlay_targets])
        if has_water and idx_streams:
            opts = [("Overlay: Water + streams", vis(True, True)), ("Overlay: Water only", vis(True, False)),
                    ("Overlay: Streams only", vis(False, True)), ("Overlay: None", vis(False, False))]
        elif has_water:
            opts = [("Overlay: Water", vis(True, True)), ("Overlay: None", vis(False, True))]
        else:
            opts = [("Overlay: Streams", vis(True, True)), ("Overlay: None", vis(True, False))]
        menus.append(dict(type="dropdown", x=0.27, y=1.0, xanchor="left", yanchor="bottom",
                          showactive=True,
                          buttons=[dict(label=lab, **spec) for lab, spec in opts]))

    t_rain = view.get("t_rain", 0.0)

    def label(t):
        return f"{t / 60:.0f} min " + ("(raining)" if t <= t_rain + 1e-6 else "(drain-down)")

    frames, sliders = [], []
    if has_water:
        frames = [go.Frame(data=[go.Surface(surfacecolor=f[1])], traces=[idx_water], name=str(i))
                  for i, f in enumerate(m["frames"])]
        steps = [dict(method="animate", label=label(f[0]),
                      args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                           transition=dict(duration=0))])
                 for i, f in enumerate(m["frames"])]
        sliders = [dict(active=0, steps=steps, x=0.12, len=0.85, y=0.02,
                        currentvalue=dict(prefix="Time: ", font=dict(size=14)),
                        pad=dict(t=10, b=10))]
        menus.append(dict(type="buttons", direction="left", x=0.02, y=0.02, xanchor="left",
                          yanchor="bottom", showactive=False, buttons=[
            dict(label="Play", method="animate",
                 args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True,
                                  transition=dict(duration=0))]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                    transition=dict(duration=0))]),
        ]))

    base = f"3D model{' - ' + spring_name if spring_name else ''} (colour = inside boundary, grey = buffer)"
    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title=dict(text=_title(base, view, exag, rain_duration_min), font=dict(size=13),
                   x=0.01, xanchor="left", y=0.985, yanchor="top"),
        scene=dict(
            aspectmode="manual",
            aspectratio=dict(x=1, y=y_ext / x_ext, z=min(relief * exag / x_ext, 1.0) or 0.05),
            xaxis=dict(title="East (m)"), yaxis=dict(title="North (m)"),
            zaxis=dict(title="Elevation (m)"),
            camera=dict(eye=dict(x=1.5, y=-1.6, z=1.0)),
        ),
        legend=dict(x=0.01, y=0.9, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=0, r=0, t=110, b=0),
        updatemenus=menus, sliders=sliders,
    )
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs=True, full_html=True, auto_play=False)
    log(f"Saved {Path(out_html).name} (vertical exaggeration x{exag:.0f})")
    return exag


# ---------------------------------------------------------------------------
# static PNG
# ---------------------------------------------------------------------------
def make_3d_png(view, out_png, spring_name="", rain_duration_min=60.0, log=print):
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import LightSource, Normalize
    from matplotlib.lines import Line2D

    m = _mesh(view)
    x, y, zc, aoi, buf = m["x"], m["y"], m["z"], m["aoi"], m["buf"]
    x_ext, y_ext = float(x[-1] + m["cell"] / 2), float(y[-1] + m["cell"] / 2)
    exag, relief = _exaggeration(zc[buf], x_ext)
    lift = max(0.006 * max(relief, 1e-6), 0.02)

    X, Y = np.meshgrid(x, y)
    ls = LightSource(azdeg=315, altdeg=40)
    zn = Normalize(vmin=float(np.nanmin(zc[aoi])), vmax=float(np.nanmax(zc[aoi])))
    rgb = ls.shade(np.where(buf, zc, np.nanmin(zc)), cmap=plt.get_cmap("terrain"), norm=zn,
                   vert_exag=exag, dx=m["cell"], dy=m["cell"], blend_mode="soft")[..., :3]
    grey = rgb.mean(axis=-1, keepdims=True) * np.ones(3)
    rgb = np.where(aoi[..., None], rgb, 0.35 * rgb + 0.65 * grey)      # buffer zone: muted grey

    dmax, peak = 0.02, None
    if m["frames"]:
        peak = max(m["frames"], key=lambda f: np.nansum(f[1]) if np.isfinite(f[1]).any() else 0.0)[1]
        if np.isfinite(peak).any():
            dmax = max(float(np.nanpercentile(peak, 99.5)), 0.02)
        a = np.clip(np.sqrt(np.nan_to_num(peak, nan=0.0) / dmax), 0, 1)[..., None] * 0.9
        rgb = rgb * (1 - a) + np.array([0.08, 0.30, 0.85]) * a
    face = np.concatenate([rgb, np.where(buf, 1.0, 0.0)[..., None]], axis=-1)

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, np.where(buf, zc, np.nan), facecolors=face, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    lines = _layers(view, m, lift)
    handles = []
    for key, colour, lw, label in (("buffer", "#ffd600", 1.8, "Buffer edge"),
                                   ("boundary", "#ff1744", 3.0, "KML boundary")):
        d = lines[key]
        if d is not None:
            ax.plot(d[0], d[1], d[2], color=colour, lw=lw, zorder=20)
            handles.append(Line2D([0], [0], color=colour, lw=lw, label=label))
    for key in sorted(lines["streams"]):
        d = lines["streams"][key]
        ax.plot(d[0], d[1], d[2], color=STREAM_COLOURS[key], lw=0.8 + 0.4 * key, zorder=15)
    if lines["streams"]:
        handles.append(Line2D([0], [0], color=STREAM_COLOURS[2], lw=2, label="Streams"))
    ax.set_box_aspect((1, y_ext / x_ext, min(relief * exag / x_ext, 1.0) or 0.05))
    ax.view_init(elev=38, azim=-62)
    from matplotlib.ticker import MaxNLocator
    ax.zaxis.set_major_locator(MaxNLocator(3))
    ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)"); ax.set_zlabel("Elevation (m)")
    what = "3D terrain and peak water depth" if peak is not None else "3D terrain"
    base = f"{what}{' - ' + spring_name if spring_name else ''}"
    ax.set_title(_title(base, view, exag, rain_duration_min), fontsize=10, fontweight="bold")
    if handles:
        ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85)
    if peak is not None:
        sm = cm.ScalarMappable(norm=Normalize(0, dmax), cmap=cm.Blues)
        cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.08)
        cb.set_label("Water depth at the wettest moment (m)")
    fig.text(0.5, 0.02, "Colour = inside boundary, grey = buffer zone", ha="center", fontsize=8)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {Path(out_png).name}")
    return exag
