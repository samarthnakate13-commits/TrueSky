"""
FastAPI backend for TrueSky (Phase 4).

Provides asynchronous job processing for night-sky cleaning and two-stage
Truth Check verification, serves rendered PNG overlays and combined reports,
runs on-demand tamper tests, and exposes 2 real bundled samples from the
Cosmothon dataset (M51_0004 and Lagoon_0059).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import logging
from pathlib import Path
import shutil
import threading
import uuid
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from starlette.exceptions import HTTPException as StarletteHTTPException

from truesky.backend.pipeline.loader import FITS_EXTENSIONS, RAW_EXTENSIONS, STANDARD_EXTENSIONS
from truesky.backend.pipeline.runner import CleaningPipelineResult, run_cleaning_pipeline
from truesky.backend.pipeline.stretch import to_uint8_rgb
from truesky.backend.truthcheck.runner import TruthCheckResult, run_truth_check
from truesky.backend.truthcheck.tamper import run_tamper_test
from truesky.backend.explain import build_explanations
from truesky.backend.report import render_combined_report


MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
SUPPORTED_EXTENSIONS = FITS_EXTENSIONS | RAW_EXTENSIONS | STANDARD_EXTENSIONS

PIPELINE_STEPS = [
    "Loading",
    "Calibration",
    "Hot pixels",
    "Trails",
    "Background",
    "Noise",
    "Truth Check",
    "Done",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "Cosmothon_2026_Dataset"
CALIBRATION_DIR = DATASET_ROOT / "Calibration_frames"
JOBS_DIR = REPO_ROOT / "outputs" / "api_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

BUNDLED_SAMPLES = {
    "m51": {
        "id": "m51",
        "name": "M51 Whirlpool Galaxy (Satellite Trail)",
        "description": "60s raw RGGB frame crossed by a bright satellite trail.",
        "path": DATASET_ROOT / "M51" / "2026-06-23_00-06-19__-10.00_60.00s_0004.fits",
    },
    "lagoon": {
        "id": "lagoon",
        "name": "Lagoon Nebula (Green Sky Glow)",
        "description": "60s raw RGGB frame with strong sky-glow gradient and noise.",
        "path": DATASET_ROOT / "Lagoon" / "2026-06-28_01-02-01__-10.20_60.00s_0059.fits",
    },
}

app = FastAPI(title="TrueSky API", version="0.4.0")
logger = logging.getLogger("truesky.api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Return all HTTP errors in a uniform {"error": "<reason>"} JSON payload."""
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return validation failures as plain-English 400 {"error": "..."} responses."""
    logger.warning("Request validation error: %s", exc)
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request payload. Please upload a valid astronomy or sky image."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Log full traceback server-side and return a plain-English JSON error to the client."""
    logger.exception("Unhandled server exception in TrueSky API")
    return JSONResponse(
        status_code=500,
        content={"error": f"Processing failed on the server: {exc}"},
    )

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


def _render_removed_png(residual_map: np.ndarray) -> np.ndarray:
    """
    Visualize non-background removed pixels around zero:
      neutral dark background = zero, bright cyan/amber = magnitude of removed signal.
    """
    mag = np.abs(residual_map.astype(np.float32))
    scale = max(float(np.percentile(mag, 99.5)), 1e-4)
    norm = np.clip(mag / scale, 0.0, 1.0)
    # Map negative (added/noise) slightly cool and positive (removed) warm amber
    pos = np.clip(residual_map / scale, 0.0, 1.0)
    neg = np.clip(-residual_map / scale, 0.0, 1.0)
    r = np.clip(0.05 + 0.90 * pos + 0.10 * norm, 0.0, 1.0)
    g = np.clip(0.05 + 0.55 * pos + 0.45 * neg, 0.0, 1.0)
    b = np.clip(0.10 + 0.85 * neg + 0.08 * norm, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=2)
    return to_uint8_rgb(rgb)


def _render_bg_model_png(model: np.ndarray) -> np.ndarray:
    """Normalize smooth 2D/3D background model to [0, 1] RGB for display."""
    m = model.astype(np.float32)
    m_min, m_max = float(np.min(m)), float(np.max(m))
    if m_max > m_min:
        vis = (m - m_min) / (m_max - m_min)
    else:
        vis = np.zeros_like(m)
    return to_uint8_rgb(vis)


def _save_job_images(
    job_dir: Path,
    cleaning: CleaningPipelineResult,
    truth: TruthCheckResult,
) -> dict[str, Path]:
    """Persist all 6 display PNG images for a completed job."""
    job_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "before": job_dir / "before.png",
        "after": job_dir / "after.png",
        "changemap": job_dir / "changemap.png",
        "staraudit": job_dir / "staraudit.png",
        "removed": job_dir / "removed.png",
        "background_model": job_dir / "background_model.png",
    }
    Image.fromarray(cleaning.before_stretched).save(paths["before"])
    Image.fromarray(cleaning.after_stretched).save(paths["after"])
    Image.fromarray(truth.changemap_u8).save(paths["changemap"])
    Image.fromarray(truth.staraudit_u8).save(paths["staraudit"])
    Image.fromarray(_render_removed_png(truth.residual.residual_map)).save(paths["removed"])
    Image.fromarray(_render_bg_model_png(cleaning.background.model)).save(paths["background_model"])
    return paths


def _serialize_audit(aud) -> dict:
    """Serialize a StarAuditResult to JSON-safe summary counts and flagged coordinates."""
    return {
        "before_total": aud.before_total,
        "after_total": aud.after_total,
        "kept_count": aud.kept_count,
        "removed_count": aud.removed_count,
        "invented_count": aud.invented_count,
        "brightness_changed_count": aud.brightness_changed_count,
        "brightness_changed_in_flat_gt20_count": aud.brightness_changed_in_flat_gt20_count,
        "under_trail_count": aud.under_trail_count,
        "trail_fragments_excluded": aud.trail_fragments_excluded,
        "excused_hot_pixels_count": aud.excused_hot_pixels_count,
        "median_flux_change_pct": aud.median_flux_change_pct,
        "trail_dilation_px": aud.trail_dilation_px,
        "removed_stars": [asdict(s) for s in aud.removed_stars[:50]],
        "invented_stars": [asdict(s) for s in aud.invented_stars[:50]],
        "changed_stars": [asdict(s) for s in aud.changed_stars[:50]],
    }


def _set_job_step(job_id: str, step: str) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["step"] = step


def _set_step_result(job_id: str, step: str, summary: str) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            results = _JOBS[job_id].setdefault("step_results", {})
            results[step] = summary


def _save_job_preview(job_id: str, job_dir: Path, preview_u8: np.ndarray) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    preview_path = job_dir / "preview.png"
    Image.fromarray(preview_u8).save(preview_path)
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["preview_path"] = preview_path
            _JOBS[job_id]["preview_ready"] = True


def _run_job(
    job_id: str,
    input_path: Path,
    display_name: str,
    cal_dir: Path | None,
    use_graxpert: bool = False,
) -> None:
    """Background worker executing cleaning, two-stage Truth Check, explanations, and PNG export."""
    job_dir = JOBS_DIR / job_id
    try:
        cleaning = run_cleaning_pipeline(
            input_path=input_path,
            on_step=lambda s: _set_job_step(job_id, s),
            use_graxpert=use_graxpert,
            calibration_dir=cal_dir,
            on_step_result=lambda st, val: _set_step_result(job_id, st, val),
            on_preview_ready=lambda arr: _save_job_preview(job_id, job_dir, arr),
        )
        _set_job_step(job_id, "Truth Check")
        truth = run_truth_check(cleaning)
        _set_step_result(job_id, "Truth Check", f"score {truth.score.score:.1f}")
        cards = build_explanations(cleaning, truth)
        image_paths = _save_job_images(job_dir, cleaning, truth)

        cal = cleaning.calibration
        payload = {
            "job_id": job_id,
            "filename": display_name,
            "width": cleaning.loaded.width,
            "height": cleaning.loaded.height,
            "file_format": cleaning.loaded.file_format,
            "is_color": cleaning.loaded.is_color,
            "is_8bit": cleaning.loaded.is_8bit,
            "used_full_res": cleaning.used_full_res,
            "elapsed_seconds": cleaning.elapsed_seconds,
            "calibration": {
                "applied": cal.applied,
                "status_label": cal.status_label,
                "dark_includes_bias": cal.dark_includes_bias,
                "bias_median": cal.bias_median,
                "dark_median": cal.dark_median,
                "light_exptime_s": cal.light_exptime_s,
                "dark_exptime_s": cal.dark_exptime_s,
                "flat_min": cal.flat_min,
                "flat_max": cal.flat_max,
                "vignetting_pct": cal.vignetting_pct,
                "clipped_below_zero_pct": cal.clipped_below_zero_pct,
                "hot_pixels_before_cal": cal.hot_pixels_before_cal,
                "hot_pixels_after_cal": cal.hot_pixels_after_cal,
                "notes": cal.notes,
            },
            "cleaning": {
                "hot_pixels_count": cleaning.hot_pixels.count,
                "trails_count": cleaning.trails.count,
                "trail_lengths_px": cleaning.trails.lengths_px,
                "trail_fill_median": cleaning.trails.fill_median,
                "trail_neighbor_median": cleaning.trails.neighbor_median,
                "trail_fill_diff_sigma": cleaning.trails.fill_diff_sigma,
                "background_method": cleaning.background.method,
                "background_method_label": cleaning.background.method_label,
                "unevenness_before": cleaning.background.unevenness_before,
                "unevenness_after": cleaning.background.unevenness_after,
                "brightest_side": cleaning.background.brightest_side,
                "brightest_pct": cleaning.background.brightest_pct,
                "channel_floors_before": cleaning.background.channel_floors_before,
                "channel_floors_after": cleaning.background.channel_floors_after,
                "noise_sigma_before": round(cleaning.denoise.sigma_before, 6),
                "noise_sigma_after": round(cleaning.denoise.sigma_after, 6),
                "noise_reduction_pct": cleaning.denoise.noise_reduction_pct,
            },
            "stage1_calibration_audit": (
                _serialize_audit(truth.calibration_audit)
                if truth.calibration_audit is not None
                else None
            ),
            "stage2_truth_check": {
                **_serialize_audit(truth.audit),
                "residual_star_count": truth.residual.removed_star_count,
                "residual_removed_sources": [asdict(r) for r in truth.residual.removed_sources[:50]],
                "extended_signal_count": truth.residual.extended_signal_count,
                "extended_signal_regions": [asdict(e) for e in truth.residual.extended_signal_regions[:20]],
                "energy_fractions": {
                    "smooth": truth.residual.smooth_fraction,
                    "noise": truth.residual.noise_fraction,
                    "structured": truth.residual.structured_fraction,
                },
                "score": asdict(truth.score),
            },
            "explanations": [asdict(card) for card in cards],
            "images": {
                name: f"/api/jobs/{job_id}/images/{name}.png"
                for name in image_paths.keys()
            },
        }

        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "step": "Done",
                    "done": True,
                    "error": None,
                    "result": payload,
                    "cleaning": cleaning,
                    "truth": truth,
                    "cards": cards,
                    "image_paths": image_paths,
                }
            )
    except ValueError as exc:
        logger.exception("Job %s rejected bad input image", job_id)
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].update(
                    {
                        "step": "Error",
                        "done": True,
                        "error": str(exc),
                        "error_status": 400,
                    }
                )
    except Exception as exc:
        logger.exception("Job %s failed unexpectedly", job_id)
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].update(
                    {
                        "step": "Error",
                        "done": True,
                        "error": f"Image processing failed: {exc}",
                        "error_status": 500,
                    }
                )


@app.get("/api/samples")
def list_samples() -> dict:
    """List the 2 bundled real astrophotography sample frames."""
    items = []
    for key, info in BUNDLED_SAMPLES.items():
        p = Path(info["path"])
        items.append(
            {
                "id": info["id"],
                "name": info["name"],
                "description": info["description"],
                "filename": p.name,
                "available": p.exists(),
            }
        )
    return {"samples": items}


@app.post("/api/process")
async def process_image(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    background_method: str = Form(default="classic"),
) -> dict:
    """
    Start a TrueSky cleaning + Truth Check job from an uploaded file (<= 200 MB)
    or a bundled sample_id ('m51' or 'lagoon').
    """
    bg_norm = (background_method or "classic").strip().lower()
    if bg_norm not in {"classic", "ai", "graxpert"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported background_method '{background_method}'. Choose 'classic' or 'ai'.",
        )
    use_graxpert = bg_norm in {"ai", "graxpert"}

    if file is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_id.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    if sample_id is not None:
        sample = BUNDLED_SAMPLES.get(sample_id.lower())
        if sample is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'.")
        src_path = Path(sample["path"])
        if not src_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample file not found on disk: {src_path.name}")
        input_path = src_path
        display_name = src_path.name
        cal_dir: Path | None = CALIBRATION_DIR if CALIBRATION_DIR.exists() else None
    else:
        assert file is not None
        orig_name = Path(file.filename or "upload.fits").name
        ext = Path(orig_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext}'. Supported: FITS, RAW, JPEG, PNG, TIFF.",
            )

        # Stream upload to disk while enforcing 200 MB maximum
        input_path = job_dir / f"input{ext}"
        total_bytes = 0
        with open(input_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    out_f.close()
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise HTTPException(status_code=413, detail="File exceeds 200 MB limit.")
                out_f.write(chunk)

        if total_bytes == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        display_name = orig_name
        # User uploads without calibration masters explicitly skip calibration
        cal_dir = None

    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "filename": display_name,
            "step": "Loading",
            "done": False,
            "error": None,
            "result": None,
            "step_results": {},
            "image_paths": {},
            "preview_ready": False,
        }

    _EXECUTOR.submit(_run_job, job_id, input_path, display_name, cal_dir, use_graxpert)
    return {"job_id": job_id, "step": "Loading"}


@app.get("/api/status/{job_id}")
def get_status(job_id: str) -> dict:
    """Return current pipeline step and completion/error status for a job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        step = job["step"]
        step_index = PIPELINE_STEPS.index(step) if step in PIPELINE_STEPS else -1
        return {
            "job_id": job_id,
            "step": step,
            "steps": PIPELINE_STEPS,
            "step_index": step_index,
            "done": job["done"],
            "error": job["error"],
            "step_results": dict(job.get("step_results") or {}),
            "preview_url": f"/api/jobs/{job_id}/images/preview.png" if job.get("preview_ready") else None,
        }


@app.get("/api/result/{job_id}")
def get_result(job_id: str) -> JSONResponse:
    """Return full computed JSON results once the job is Done."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job["error"]:
            status_code = int(job.get("error_status", 500))
            return JSONResponse(status_code=status_code, content={"error": job["error"]})
        if not job["done"] or job["result"] is None:
            return JSONResponse(status_code=202, content={"job_id": job_id, "step": job["step"], "done": False})
        return JSONResponse(status_code=200, content=job["result"])


@app.get("/api/jobs/{job_id}/images/{image_name}.png")
def get_job_image(job_id: str, image_name: str) -> FileResponse:
    """Serve one of the rendered output PNG images for a completed job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if image_name == "preview":
            path = job.get("preview_path")
        else:
            image_paths = job.get("image_paths") or {}
            path = image_paths.get(image_name)
    if path is None or not Path(path).exists():
        raise HTTPException(status_code=404, detail=f"Image '{image_name}' not found.")
    return FileResponse(path, media_type="image/png")


@app.post("/api/tamper/{job_id}")
def run_job_tamper_test(job_id: str) -> dict:
    """Run the deterministic 5-fake / 5-dimmed tamper test on a completed job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job["error"]:
            status_code = int(job.get("error_status", 500))
            return JSONResponse(status_code=status_code, content={"error": job["error"]})
        if not job["done"] or "cleaning" not in job or "truth" not in job:
            raise HTTPException(status_code=409, detail="Job is still processing.")
        cleaning: CleaningPipelineResult = job["cleaning"]
        truth: TruthCheckResult = job["truth"]

    tamper = run_tamper_test(
        cleaned_linear=cleaning.denoise.image,
        before_stars=truth.before_stars,
        after_stars=truth.after_stars,
        pedestal=cleaning.background.pedestal,
        trail_mask=cleaning.trails.mask,
    )
    return {
        "job_id": job_id,
        "fake_stars_injected": tamper.fake_stars_injected,
        "fake_stars_caught": tamper.fake_stars_caught,
        "dimmed_stars_applied": tamper.dimmed_stars_applied,
        "dimmed_stars_caught": tamper.dimmed_stars_caught,
        "fake_coords": tamper.fake_coords,
        "dimmed_coords": tamper.dimmed_coords,
        "passed": tamper.passed,
        "summary": tamper.summary,
    }


@app.get("/api/report/{job_id}")
def get_report(job_id: str) -> FileResponse:
    """Generate and download a single combined PNG report for a completed job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job["error"]:
            status_code = int(job.get("error_status", 500))
            return JSONResponse(status_code=status_code, content={"error": job["error"]})
        if not job["done"] or "cleaning" not in job:
            raise HTTPException(status_code=409, detail="Job is still processing.")
        cleaning: CleaningPipelineResult = job["cleaning"]
        truth: TruthCheckResult = job["truth"]
        cards = job["cards"]
        filename = job["filename"]

    report_path = JOBS_DIR / job_id / "report.png"
    if not report_path.exists():
        title = Path(filename).stem
        report_img = render_combined_report(title, filename, cleaning, truth, cards)
        Image.fromarray(report_img).save(report_path)

    return FileResponse(
        report_path,
        media_type="image/png",
        filename=f"truesky_report_{job_id}.png",
    )
