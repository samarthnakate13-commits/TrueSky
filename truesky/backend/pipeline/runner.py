"""
End-to-end Phase 1 cleaning pipeline runner for TrueSky.

Executes loading -> optional raw Bayer calibration -> hot pixel removal ->
satellite trail removal -> background glow extraction & sky color balance ->
star-safe denoising -> display stretch in strict deterministic order while
keeping the raw debayered original array read-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import time
import cv2
import numpy as np
from PIL import Image

from .loader import LoadedImage, debayer_array, load_image
from .calibrate import CalibrationResult, calibrate_frame
from .hot_pixels import HotPixelResult, remove_hot_pixels, remove_hot_pixels_bayer
from .trails import TrailResult, remove_trails
from .background import BackgroundResult, remove_background
from .denoise import DenoiseResult, denoise_image
from .stretch import StretchParams, apply_display_stretch, compute_stretch_params, to_uint8_rgb


ProgressCallback = Callable[[str], None]
StepResultCallback = Callable[[str, str], None]
PreviewCallback = Callable[[np.ndarray], None]


@dataclass
class CleaningPipelineResult:
    """Complete outputs and intermediate results from the Phase 1 cleaning pipeline."""

    loaded: LoadedImage
    working_original: np.ndarray          # Read-only raw debayered linear array used for Truth Check 'before'
    calibration: CalibrationResult
    hot_pixels: HotPixelResult
    trails: TrailResult
    background: BackgroundResult
    denoise: DenoiseResult
    stretch_params: StretchParams
    before_stretched: np.ndarray          # uint8 RGB
    after_stretched: np.ndarray           # uint8 RGB
    elapsed_seconds: float
    used_full_res: bool


def _resolve_calibration_dir(input_path: Path, calibration_dir: str | Path | None) -> Path | None:
    """Resolve explicit or auto-discovered Calibration_frames folder."""
    if calibration_dir is None:
        return None
    if str(calibration_dir) != "auto":
        return Path(calibration_dir)
    for parent in (input_path.parent, input_path.parent.parent):
        candidate = parent / "Calibration_frames"
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def run_cleaning_pipeline(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    on_step: ProgressCallback | None = None,
    use_graxpert: bool = False,
    calibration_dir: str | Path | None = "auto",
    on_step_result: StepResultCallback | None = None,
    on_preview_ready: PreviewCallback | None = None,
) -> CleaningPipelineResult:
    """
    Run the complete cleaning pipeline on an image file.

    Never mutates loaded.original. Calibration (when masters exist and match)
    runs on the raw Bayer mosaic before debayering, while loaded.original stays
    the uncalibrated raw debayered array for Truth Check comparisons.
    """
    t_start = time.perf_counter()
    if on_step:
        on_step("Loading")

    fpath = Path(input_path)
    loaded = load_image(fpath)

    total_pixels = loaded.width * loaded.height
    if max(loaded.width, loaded.height) > 4000 and total_pixels > 20_000_000:
        working_orig = loaded.working_copy
        used_full_res = False
    else:
        working_orig = loaded.original
        used_full_res = True
    loaded.used_full_res_checks = used_full_res
    if on_step_result:
        on_step_result("Loading", f"{loaded.width}×{loaded.height} {loaded.file_format}")
    if on_preview_ready:
        max_dim = max(working_orig.shape[:2])
        if max_dim > 1200:
            sc = 1200.0 / float(max_dim)
            pw = max(1, int(round(working_orig.shape[1] * sc)))
            ph = max(1, int(round(working_orig.shape[0] * sc)))
            small_orig = cv2.resize(working_orig, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            small_orig = working_orig
        prev_params = compute_stretch_params(small_orig)
        prev_u8 = to_uint8_rgb(apply_display_stretch(small_orig, prev_params, is_calibrated_after=False))
        on_preview_ready(prev_u8)

    if on_step:
        on_step("Calibration")
    resolved_cal_dir = _resolve_calibration_dir(fpath, calibration_dir)
    if used_full_res:
        cal_res = calibrate_frame(loaded, calibration_dir=resolved_cal_dir)
    else:
        cal_res = CalibrationResult(
            applied=False,
            status_label="Calibration: skipped — frame downscaled for speed",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    if cal_res.applied and cal_res.calibrated_rgb is not None:
        # Count raw Bayer hot pixels before dark/flat calibration vs after pre-debayer fix
        hp_before_cal = (
            remove_hot_pixels_bayer(loaded.raw_bayer).count
            if loaded.raw_bayer is not None
            else remove_hot_pixels(working_orig).count
        )
        cleaning_input = cal_res.calibrated_rgb
        bayer_hp_mask = cal_res.bayer_hot_pixels_mask
        dark_hp_count = cal_res.dark_hot_pixels_count
    else:
        hp_before_cal = None
        if used_full_res and loaded.raw_bayer is not None and loaded.bayer_pattern:
            # Fix hot pixels on raw Bayer sub-channels BEFORE debayering even without masters
            hp_raw = remove_hot_pixels_bayer(loaded.raw_bayer)
            cleaning_input = debayer_array(hp_raw.image, loaded.bayer_pattern)
            bayer_hp_mask = hp_raw.mask
            dark_hp_count = 0
        else:
            cleaning_input = working_orig
            bayer_hp_mask = None
            dark_hp_count = 0

    if on_step_result:
        if cal_res.applied and cal_res.vignetting_pct is not None:
            on_step_result("Calibration", f"{round(cal_res.vignetting_pct)}% darker corners fixed")
        elif cal_res.applied:
            on_step_result("Calibration", "applied")
        else:
            on_step_result("Calibration", "skipped")

    if on_step:
        on_step("Hot pixels")
    post_hp = remove_hot_pixels(cleaning_input)
    if bayer_hp_mask is not None:
        combined_mask = bayer_hp_mask | post_hp.mask
        hp_res = HotPixelResult(
            image=post_hp.image,
            mask=combined_mask,
            count=int(np.count_nonzero(combined_mask)),
            dark_hot_count=dark_hp_count,
        )
    else:
        hp_res = post_hp
    if cal_res.applied:
        cal_res.hot_pixels_before_cal = hp_before_cal
        cal_res.hot_pixels_after_cal = cal_res.bayer_hot_pixels_count

    if on_step_result:
        on_step_result("Hot pixels", f"{hp_res.count} fixed")

    if on_step:
        on_step("Trails")
    trail_res = remove_trails(hp_res.image)
    if on_step_result:
        on_step_result("Trails", f"{trail_res.count} found")

    if on_step:
        on_step("Background")
    bg_res = remove_background(
        trail_res.image,
        extra_mask=trail_res.mask,
        use_graxpert=use_graxpert,
    )
    if on_step_result:
        if bg_res.method == "graxpert":
            on_step_result("Background", "AI (GraXpert)")
        elif bg_res.method == "classic_fallback":
            on_step_result("Background", "classic (AI not available)")
        else:
            on_step_result("Background", "classic")

    if on_step:
        on_step("Noise")
    denoise_res = denoise_image(
        bg_res.image,
        exclude_mask=trail_res.mask,
    )
    if on_step_result:
        if loaded.is_8bit:
            on_step_result("Noise", "8-bit (skipped)")
        else:
            on_step_result("Noise", f"grain −{round(denoise_res.noise_reduction_pct)}%")

    stretch_params = compute_stretch_params(
        working_orig,
        calibration_offset=cal_res.dark_pedestal_removed if cal_res.applied else 0.0,
    )
    before_stretched = to_uint8_rgb(apply_display_stretch(working_orig, stretch_params, is_calibrated_after=False))
    after_stretched = to_uint8_rgb(apply_display_stretch(denoise_res.image, stretch_params, is_calibrated_after=cal_res.applied))

    elapsed = round(time.perf_counter() - t_start, 2)

    result = CleaningPipelineResult(
        loaded=loaded,
        working_original=working_orig,
        calibration=cal_res,
        hot_pixels=hp_res,
        trails=trail_res,
        background=bg_res,
        denoise=denoise_res,
        stretch_params=stretch_params,
        before_stretched=before_stretched,
        after_stretched=after_stretched,
        elapsed_seconds=elapsed,
        used_full_res=used_full_res,
    )

    if output_dir is not None:
        save_intermediate_outputs(result, Path(output_dir))

    return result


def _save_mask_png(mask: np.ndarray, path: Path) -> None:
    """Save a boolean or [0, 1] mask as a grayscale PNG."""
    u8 = np.clip(np.round(mask.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def save_intermediate_outputs(result: CleaningPipelineResult, out_dir: Path) -> None:
    """Save every intermediate result and display preview into output_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    params = result.stretch_params
    is_cal = result.calibration.applied

    Image.fromarray(result.before_stretched).save(out_dir / "00_before.png")
    Image.fromarray(
        to_uint8_rgb(apply_display_stretch(result.hot_pixels.image, params, is_calibrated_after=is_cal))
    ).save(out_dir / "01_after_hot_pixels.png")
    _save_mask_png(result.hot_pixels.mask, out_dir / "01_hot_pixels_mask.png")

    Image.fromarray(
        to_uint8_rgb(apply_display_stretch(result.trails.image, params, is_calibrated_after=is_cal))
    ).save(out_dir / "02_after_trails.png")
    _save_mask_png(result.trails.mask, out_dir / "02_trails_mask.png")

    Image.fromarray(
        to_uint8_rgb(apply_display_stretch(result.background.image, params, is_calibrated_after=is_cal))
    ).save(out_dir / "03_after_background.png")
    bg_m = result.background.model
    bg_min, bg_max = float(np.min(bg_m)), float(np.max(bg_m))
    if bg_max > bg_min:
        bg_vis = (bg_m - bg_min) / (bg_max - bg_min)
    else:
        bg_vis = np.zeros_like(bg_m)
    Image.fromarray(to_uint8_rgb(bg_vis)).save(out_dir / "03_background_model.png")

    Image.fromarray(result.after_stretched).save(out_dir / "04_after_denoise_final.png")
    _save_mask_png(result.denoise.star_mask, out_dir / "04_star_protection_mask.png")
