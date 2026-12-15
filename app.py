"""
Web front-end for terrain_maps.py.

Run:
    pip install -r requirements.txt      (GDAL must be installed separately, see README)
    python app.py                        -> http://127.0.0.1:8080

Environment variables:
    HOST            bind address (default 127.0.0.1; use 0.0.0.0 to expose on your network)
    PORT            port (default 8080)
    LOCAL_DEM_DIR   optional folder of DEM files on THIS machine. When set, the form offers a
                    "use server DEM library" checkbox; the best file/tiles for the boundary
                    are picked automatically. The path itself is never taken from the browser.
    MAX_UPLOAD_MB   upload limit for KML + local DEM files together (default 2048)

Design notes
- Jobs run in a background thread, ONE AT A TIME (matplotlib/GDAL are heavy and not
  thread-safe in the way this script uses them). Others show as "queued".
- The OpenTopography key is used only inside the worker thread. It is never stored
  in the job record, never written to disk, and is scrubbed from any error text.
- Jobs and their files are kept in memory/temp for 6 hours, then deleted.
"""

import matplotlib

matplotlib.use("Agg")  # must happen before anything imports pyplot

import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

import local_dem
import terrain_maps

JOB_ROOT = Path(tempfile.gettempdir()) / "terrain_web_jobs"
JOB_ROOT.mkdir(parents=True, exist_ok=True)
JOB_TTL_SECONDS = 6 * 3600
DEM_TYPES = {"SRTMGL1", "SRTMGL3", "NASADEM", "COP30", "COP90", "AW3D30"}
DOWNLOADABLE = {
    "dem_plot.png", "slope_plot.png", "aspect_plot.png",
    "drainage_plot.png", "velocity_min_plot.png", "velocity_max_plot.png",
    "cropped_dem.tif", "slope.tif", "aspect.tif",
    "velocity_min.tif", "velocity_max.tif", "streams.geojson", "streams.kml",
    "waterlogging_min_plot.png", "waterlogging_max_plot.png",
    "runoff_flow_min_plot.png", "runoff_flow_max_plot.png", "terrain_3d.png", "terrain_3d.html",
    "water_depth_max_min.tif", "water_depth_final_min.tif",
    "water_depth_max_max.tif", "water_depth_final_max.tif",
    "terrain_maps.zip",
}
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")

_server_dir = os.environ.get("LOCAL_DEM_DIR", "").strip()
SERVER_DEM_DIR = Path(_server_dir).expanduser() if _server_dir and Path(_server_dir).expanduser().is_dir() else None

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "2048")) * 1024 * 1024
KML_MAX_BYTES = 25 * 1024 * 1024

jobs = {}
jobs_lock = threading.Lock()
run_lock = threading.Lock()  # serialises the heavy work


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _number(form, name, default, lo, hi, integer=False):
    raw = (form.get(name) or "").strip()
    if raw == "":
        return default
    try:
        value = int(raw) if integer else float(raw)
    except ValueError:
        raise ValueError(f"'{name}' must be a number.")
    if not (lo <= value <= hi):
        raise ValueError(f"'{name}' must be between {lo:g} and {hi:g}.")
    return value


def _cleanup_old_jobs():
    now = time.time()
    with jobs_lock:
        stale = [jid for jid, j in jobs.items()
                 if now - j["created"] > JOB_TTL_SECONDS and j["status"] in ("done", "error")]
        for jid in stale:
            jobs.pop(jid, None)
    for folder in JOB_ROOT.iterdir():
        try:
            if folder.is_dir() and now - folder.stat().st_mtime > JOB_TTL_SECONDS:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


def _slug(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "terrain_maps"


def _worker(job_id, folder, kml_path, api_key, params):
    job = jobs[job_id]

    def scrub(text):
        text = str(text)
        return text.replace(api_key, "***") if api_key else text  # empty key would mangle the text

    def log(msg):
        with jobs_lock:
            job["log"].append(scrub(msg))

    def progress(pct):
        job["progress"] = pct

    with run_lock:
        job["status"] = "running"
        try:
            result = terrain_maps.run_pipeline(
                kml_path, folder, api_key, log=log, progress=progress, **params)

            # Remove big intermediates, then bundle the deliverables
            for name in ("dem.tif", "upscaled_dem.tif"):
                (folder / name).unlink(missing_ok=True)
            files = [p for p in result["maps"] + result["rasters"] if Path(p).exists()]
            with zipfile.ZipFile(folder / "terrain_maps.zip", "w", zipfile.ZIP_DEFLATED) as zf:
                for p in files:
                    zf.write(p, Path(p).name)
            with jobs_lock:
                job["maps"] = [Path(p).name for p in result["maps"] if Path(p).exists()]
                job["rasters"] = [Path(p).name for p in result["rasters"] if Path(p).exists()]
                job["warnings"] = [scrub(w) for w in result.get("warnings", [])]
                job["notes"] = [scrub(n) for n in result.get("notes", [])]
                job["status"] = "done"
        except Exception as exc:  # noqa: BLE001 - report everything to the user
            with jobs_lock:
                job["error"] = scrub(exc) or exc.__class__.__name__
                job["status"] = "error"
        finally:
            shutil.rmtree(folder / "local_dems", ignore_errors=True)  # free the uploaded DEMs


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(_exc):
    limit = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return jsonify(error=f"Upload is too large (limit {limit} MB in total). Use the server DEM "
                         f"library (LOCAL_DEM_DIR) for big DEMs, or raise MAX_UPLOAD_MB."), 413



@app.get("/")
def index():
    return render_template("index.html", dem_types=sorted(DEM_TYPES),
                           server_dems=SERVER_DEM_DIR is not None,
                           dem_extensions=",".join(sorted(local_dem.DEM_EXTENSIONS)))


@app.post("/api/jobs")
def create_job():
    form = request.form
    api_key = (form.get("api_key") or "").strip()

    uploads = [f for f in request.files.getlist("local_dems") if f and f.filename]
    for f in uploads:
        if Path(f.filename).suffix.lower() not in local_dem.DEM_EXTENSIONS:
            return jsonify(error=f"'{f.filename}' is not a supported DEM type "
                                 f"({', '.join(sorted(local_dem.DEM_EXTENSIONS))})."), 400
    use_server_dems = form.get("use_server_dems") == "on" and SERVER_DEM_DIR is not None
    if not api_key and not uploads and not use_server_dems:
        return jsonify(error="Enter your OpenTopography API key, or choose local DEM files."), 400

    kml = request.files.get("kml")
    if kml is None or not kml.filename:
        return jsonify(error="Choose a boundary .kml file."), 400
    if not kml.filename.lower().endswith(".kml"):
        return jsonify(error="The boundary must be a .kml file (KMZ is not supported)."), 400

    dem_type = form.get("dem_type", "SRTMGL1")
    if dem_type not in DEM_TYPES:
        return jsonify(error="Unknown DEM type."), 400

    try:
        params = dict(
            spring_name=(form.get("spring_name") or "").strip()[:80],
            interval=_number(form, "interval", 5.0, 0.5, 500),
            buffer=_number(form, "buffer", 200.0, 0, 2000),
            subdivide=_number(form, "subdivide", 5, 1, 10, integer=True),
            zoom=_number(form, "zoom", 18, 10, 19, integer=True),
            dem_type=dem_type,
            use_basemap=form.get("basemap") == "on",
            run_hydrology=form.get("hydrology") == "on",
            run_simulation=form.get("simulation") == "on",
            view3d=form.get("view3d") == "on",
            rain_duration_min=_number(form, "rain_duration_min", 60.0, 1, 720),
            rain_min=_number(form, "rain_min", 10.0, 0.1, 500),
            rain_max=_number(form, "rain_max", 100.0, 0.1, 500),
            stream_threshold_ha=_number(form, "stream_threshold_ha", 5.0, 0.05, 1000),
            runoff_coef=_number(form, "runoff_coef", 0.5, 0.05, 1),
            manning_overland=_number(form, "manning_overland", 0.15, 0.01, 1),
            manning_channel=_number(form, "manning_channel", 0.05, 0.01, 0.3),
        )
        if params["rain_min"] > params["rain_max"]:
            raise ValueError("Minimum rainfall cannot be larger than maximum rainfall.")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    _cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    folder = JOB_ROOT / job_id
    folder.mkdir(parents=True)
    kml_path = folder / "input.kml"
    kml.save(kml_path)
    if kml_path.stat().st_size > KML_MAX_BYTES:
        shutil.rmtree(folder, ignore_errors=True)
        return jsonify(error="The KML file is larger than 25 MB."), 400

    local_paths = []
    if uploads:
        dem_dir = folder / "local_dems"
        dem_dir.mkdir()
        for i, f in enumerate(uploads):
            sub = dem_dir / f"{i:03d}"  # one folder per upload keeps the original file name
            sub.mkdir()
            dest = sub / (secure_filename(f.filename) or "dem.tif")
            f.save(dest)
            local_paths.append(str(dest))
    if use_server_dems:
        local_paths.append(str(SERVER_DEM_DIR))
    params["local_dems"] = local_paths

    with jobs_lock:
        jobs[job_id] = {
            "created": time.time(), "status": "queued", "progress": 0,
            "log": [], "error": None, "maps": [], "rasters": [], "warnings": [], "notes": [],
            "zip_name": _slug(params["spring_name"]) + "_terrain_maps.zip",
        }
    threading.Thread(target=_worker, args=(job_id, folder, kml_path, api_key, params),
                     daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    if not JOB_ID_RE.match(job_id):
        abort(404)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="Job not found (it may have expired)."), 404
        since = request.args.get("since", default=0, type=int)
        return jsonify(
            status=job["status"], progress=job["progress"], error=job["error"],
            log=job["log"][since:], log_len=len(job["log"]),
            maps=job["maps"], rasters=job["rasters"], warnings=job["warnings"],
            notes=job["notes"],
        )


@app.get("/jobs/<job_id>/files/<name>")
def job_file(job_id, name):
    if not JOB_ID_RE.match(job_id) or name not in DOWNLOADABLE:
        abort(404)
    folder = JOB_ROOT / job_id
    if not (folder / name).is_file():
        abort(404)
    as_attachment = request.args.get("dl") == "1"
    download_name = None
    if name == "terrain_maps.zip":
        as_attachment = True
        with jobs_lock:
            download_name = jobs.get(job_id, {}).get("zip_name")
    return send_from_directory(folder, name, as_attachment=as_attachment,
                               download_name=download_name)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", "8080")), threaded=True)
