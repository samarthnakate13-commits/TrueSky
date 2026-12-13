"""
Master calibration (Bias, Dark, Flat) for raw RGGB Bayer FITS frames in TrueSky.

Identifies Master_Bias, Master_Dark, and Master_Flat by filename / EXPTIME,
checks shape and exposure match against the raw light frame, verifies whether
Master_Dark already includes the bias pedestal, applies (light - dark) / flat_norm
with per-Bayer-subchannel flat normalization before debayering, and reports full
vignetting and clipping diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from astropy.io import fits

from .loader import LoadedImage, debayer_array, _normalize_fits_array
from .hot_pixels import build_dark_hot_pixel_mask, remove_hot_pixels_bayer


@dataclass
class CalibrationResult:
    """Outputs and diagnostics from raw Bayer frame calibration."""

    applied: bool
    status_label: str
    calibrated_rgb: np.ndarray | None
    flat_norm_lum: np.ndarray | None          # 2D (H, W) flat-norm map for audit cross-check
    dark_includes_bias: bool | None = None
    bias_median: float | None = None
    dark_median: float | None = None
    light_exptime_s: float | None = None
    dark_exptime_s: float | None = None
    flat_min: float | None = None
    flat_max: float | None = None
    vignetting_pct: float | None = None
    clipped_below_zero_pct: float = 0.0
    hot_pixels_before_cal: int | None = None
    hot_pixels_after_cal: int | None = None
    dark_pedestal_removed: float = 0.0
    bayer_hot_pixels_count: int = 0
    bayer_hot_pixels_mask: np.ndarray | None = None
    dark_hot_pixels_count: int = 0
    dark_hot_pixels_mask: np.ndarray | None = None
    notes: str = ""


def _discover_masters(cal_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Find bias, dark, and flat master FITS paths by filename and fallback EXPTIME."""
    bias_path: Path | None = None
    dark_path: Path | None = None
    flat_path: Path | None = None

    fits_files = sorted(
        p for p in cal_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".fit", ".fits", ".fts"}
    )
    for p in fits_files:
        low = p.name.lower()
        if "bias" in low and bias_path is None:
            bias_path = p
        elif "dark" in low and dark_path is None:
            dark_path = p
        elif "flat" in low and flat_path is None:
            flat_path = p

    # Fallback to EXPTIME if filenames are non-standard
    if bias_path is None or dark_path is None or flat_path is None:
        for p in fits_files:
            with fits.open(p, memmap=True, do_not_scale_image_data=True) as hdul:
                exp = float(hdul[0].header.get("EXPTIME", hdul[0].header.get("EXPOSURE", -1.0)))
            if exp >= 0.0:
                if exp < 0.001 and bias_path is None:
                    bias_path = p
                elif exp >= 1.0 and dark_path is None:
                    dark_path = p
                elif 0.001 <= exp < 1.0 and flat_path is None:
                    flat_path = p

    return bias_path, dark_path, flat_path


def _read_master_2d(path: Path) -> tuple[np.ndarray, float | None]:
    """Read a 2D master FITS frame normalized to float32 [0, 1] and its EXPTIME."""
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                arr = _normalize_fits_array(hdu.data)
                exp_raw = hdu.header.get("EXPTIME", hdu.header.get("EXPOSURE"))
                exp = float(exp_raw) if exp_raw is not None else None
                return arr, exp
    raise ValueError(f"No 2D data found in calibration file {path.name}")


def _compute_bayer_flat_norm(flat_sub: np.ndarray) -> np.ndarray:
    """Normalize (flat - bias) to median 1.0 separately for each 2x2 Bayer sub-channel."""
    flat_norm = np.ones_like(flat_sub, dtype=np.float32)
    for r in (0, 1):
        for c in (0, 1):
            sub = flat_sub[r::2, c::2]
            med = float(np.median(sub))
            if med <= 1e-6:
                raise ValueError(f"Flat sub-channel ({r},{c}) median is near zero ({med:.6f})")
            flat_norm[r::2, c::2] = sub / med
    return flat_norm


def calibrate_frame(
    loaded: LoadedImage,
    calibration_dir: str | Path | None = None,
) -> CalibrationResult:
    """
    Apply Master Bias / Dark / Flat calibration on raw RGGB data before debayering.

    Never fakes calibration: if masters are missing, shapes mismatch, exposure
    mismatches, or the input is already debayered, skips cleanly with a reason.
    """
    if calibration_dir is None:
        return CalibrationResult(
            applied=False,
            status_label="Calibration: skipped — no calibration frames provided",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    if loaded.raw_bayer is None or not loaded.bayer_pattern:
        return CalibrationResult(
            applied=False,
            status_label="Calibration: skipped — image is not raw Bayer mosaic data",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    cal_path = Path(calibration_dir)
    if not cal_path.exists() or not cal_path.is_dir():
        return CalibrationResult(
            applied=False,
            status_label=f"Calibration: skipped — folder not found ({cal_path.name})",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    bias_p, dark_p, flat_p = _discover_masters(cal_path)
    missing = [name for name, p in [("Master_Bias", bias_p), ("Master_Dark", dark_p), ("Master_Flat", flat_p)] if p is None]
    if missing:
        return CalibrationResult(
            applied=False,
            status_label=f"Calibration: skipped — missing {', '.join(missing)}",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    try:
        bias, _ = _read_master_2d(bias_p)  # type: ignore[arg-type]
        dark, dark_exp = _read_master_2d(dark_p)  # type: ignore[arg-type]
        flat, _ = _read_master_2d(flat_p)  # type: ignore[arg-type]
    except Exception as exc:
        return CalibrationResult(
            applied=False,
            status_label=f"Calibration: skipped — failed reading masters ({exc})",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    raw = loaded.raw_bayer
    if bias.shape != raw.shape or dark.shape != raw.shape or flat.shape != raw.shape:
        return CalibrationResult(
            applied=False,
            status_label=(
                f"Calibration: skipped — shape mismatch (light {raw.shape}, "
                f"bias {bias.shape}, dark {dark.shape}, flat {flat.shape})"
            ),
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    light_exp = loaded.exposure_s
    if light_exp is not None and dark_exp is not None and abs(light_exp - dark_exp) > 0.5:
        return CalibrationResult(
            applied=False,
            status_label=f"Calibration: skipped — dark exposure ({dark_exp:.1f}s) != light exposure ({light_exp:.1f}s)",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    bias_med = float(np.median(bias))
    dark_med = float(np.median(dark))
    # If dark median sits near bias median, dark already contains the bias pedestal
    dark_includes_bias = abs(dark_med - bias_med) < max(0.25 * bias_med, 0.005)

    try:
        flat_sub = flat.astype(np.float32) - bias.astype(np.float32)
        flat_norm = _compute_bayer_flat_norm(flat_sub)
    except Exception as exc:
        return CalibrationResult(
            applied=False,
            status_label=f"Calibration: skipped — invalid flat frame ({exc})",
            calibrated_rgb=None,
            flat_norm_lum=None,
        )

    flat_min = float(np.min(flat_norm))
    flat_max = float(np.max(flat_norm))
    vignetting_pct = max(0.0, (1.0 - flat_min / max(flat_max, 1e-6)) * 100.0)

    safe_flat = np.maximum(flat_norm, 0.05).astype(np.float32)
    if dark_includes_bias:
        numerator = raw.astype(np.float32) - dark.astype(np.float32)
        dark_pedestal = dark_med
        bias_note = f"Master_Dark already includes bias (bias median {bias_med:.4f} vs dark median {dark_med:.4f})"
    else:
        numerator = raw.astype(np.float32) - bias.astype(np.float32) - dark.astype(np.float32)
        dark_pedestal = bias_med + dark_med
        bias_note = f"Subtracted Master_Bias ({bias_med:.4f}) + Master_Dark ({dark_med:.4f})"

    calibrated_raw = numerator / safe_flat
    clipped_pct = float(np.mean(calibrated_raw < 0.0) * 100.0)
    calibrated_raw = np.clip(calibrated_raw, 0.0, 1.0).astype(np.float32)

    # Fix hot pixels on raw Bayer sub-channels (plus Master_Dark >5-sigma map) BEFORE debayering
    dark_hot_mask = build_dark_hot_pixel_mask(dark, sigma_thresh=5.0)
    hp_bayer = remove_hot_pixels_bayer(
        calibrated_raw,
        dark_hot_mask=dark_hot_mask,
        sigma_thresh=8.0,
    )

    calibrated_rgb = debayer_array(hp_bayer.image, loaded.bayer_pattern)
    # Build 2D flat-norm map averaged across 2x2 Bayer blocks for audit lookup
    block_mean = 0.25 * (
        safe_flat[0::2, 0::2] + safe_flat[0::2, 1::2] + safe_flat[1::2, 0::2] + safe_flat[1::2, 1::2]
    )
    flat_norm_lum = np.repeat(np.repeat(block_mean, 2, axis=0), 2, axis=1).astype(np.float32)

    return CalibrationResult(
        applied=True,
        status_label="Calibration: applied (Bias, Dark, Flat)",
        calibrated_rgb=calibrated_rgb,
        flat_norm_lum=flat_norm_lum,
        dark_includes_bias=dark_includes_bias,
        bias_median=round(bias_med, 6),
        dark_median=round(dark_med, 6),
        light_exptime_s=light_exp,
        dark_exptime_s=dark_exp,
        flat_min=round(flat_min, 4),
        flat_max=round(flat_max, 4),
        vignetting_pct=round(vignetting_pct, 1),
        clipped_below_zero_pct=round(clipped_pct, 3),
        dark_pedestal_removed=dark_pedestal,
        bayer_hot_pixels_count=hp_bayer.count,
        bayer_hot_pixels_mask=hp_bayer.mask,
        dark_hot_pixels_count=hp_bayer.dark_hot_count,
        dark_hot_pixels_mask=dark_hot_mask,
        notes=f"{bias_note}; fixed {hp_bayer.count} raw Bayer hot px (+{hp_bayer.dark_hot_count} Master_Dark >5σ) pre-debayer",
    )
