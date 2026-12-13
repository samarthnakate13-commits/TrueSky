"""
Multi-frame astrophotography stacker for TrueSky.

Reads a folder of same-target exposure frames, calibrates each raw Bayer frame
before debayering, picks the sharpest reference frame with the most detected
stars, aligns every frame to that reference using astroalign star triangles,
and combines them with a tiled iterative sigma-clipped mean (kappa = 3) so
peak memory stays under 4 GB while satellite trails and transient glitches are
rejected and mapped per pixel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import resource
import sys
import tempfile
import time
import astroalign as aa
from astropy.io import fits
import cv2
import numpy as np
import sep

from .calibrate import CalibrationResult, calibrate_frame
from .loader import FITS_EXTENSIONS, RAW_EXTENSIONS, STANDARD_EXTENSIONS, load_image, to_luminance
from truesky.backend.truthcheck.stars import detect_stars, subtract_common_background


SUPPORTED_STACK_EXTENSIONS = FITS_EXTENSIONS | RAW_EXTENSIONS | STANDARD_EXTENSIONS


@dataclass
class SkippedFrame:
    """Record of a frame skipped during stacking and the plain-English reason."""

    filename: str
    reason: str


@dataclass
class StackResult:
    """Outputs and diagnostics from multi-frame calibration, alignment, and stacking."""

    stacked_image: np.ndarray           # Linear float32 [0, 1] stacked array
    rejection_map: np.ndarray           # 2D uint16 count of frames rejected at each pixel
    reference_image: np.ndarray         # Reference calibrated linear image (float32)
    reference_filename: str
    reference_star_count: int
    reference_fwhm_px: float
    frames_total: int
    frames_used: int
    frames_skipped: int
    skipped_frames: list[SkippedFrame] = field(default_factory=list)
    aligned_filenames: list[str] = field(default_factory=list)
    total_rejected_pixels: int = 0      # Sum of rejected frame-pixel samples across image
    pixels_with_any_rejection: int = 0  # Number of unique (y, x) pixels with rejection >= 1
    noise_sigma_single: float = 0.0
    noise_sigma_stack: float = 0.0
    noise_improvement_factor: float = 1.0
    elapsed_seconds: float = 0.0
    peak_ram_mb: float = 0.0
    calibration_applied_count: int = 0
    crop_box: tuple[int, int, int, int] | None = None  # (y0, y1, x0, x1) >= 80% coverage
    min_coverage_frames: int = 0
    total_valid_samples: int = 0
    frame_scales: list[float] = field(default_factory=list)
    tracked_frame_rejection_mask: np.ndarray | None = None


def _get_peak_ram_mb() -> float:
    """Return current process peak RSS memory in MiB (macOS reports bytes, Linux KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(rss) / (1024.0 * 1024.0), 1)
    return round(float(rss) / 1024.0, 1)


def _measure_stars_and_fwhm(img_linear: np.ndarray) -> tuple[int, float, float]:
    """Count 5-sigma stars, compute median Gaussian FWHM in px, and sky RMS."""
    stars = detect_stars(img_linear)
    count = int(len(stars.x))
    if count == 0:
        return 0, 0.0, float(stars.global_rms)
    # Bivariate Gaussian FWHM ~ 2.3548 * 0.5 * (a + b)
    fwhm_vals = 2.3548 * 0.5 * (stars.a + stars.b)
    valid = np.isfinite(fwhm_vals) & (fwhm_vals > 0.5) & (fwhm_vals < 25.0)
    med_fwhm = float(np.median(fwhm_vals[valid])) if np.any(valid) else 0.0
    return count, round(med_fwhm, 2), float(stars.global_rms)


def _estimate_bg_sigma(img_linear: np.ndarray) -> float:
    """Measure background noise sigma on luminance using masked MAD / sep RMS."""
    lum = np.ascontiguousarray(to_luminance(img_linear), dtype=np.float32)
    h, w = lum.shape
    bw = max(32, min(128, w // 12))
    bh = max(32, min(128, h // 12))
    bkg = sep.Background(lum, bw=bw, bh=bh, fw=3, fh=3)
    sub = lum - bkg.back()
    med = float(np.median(sub))
    mad_sig = float(1.4826 * np.median(np.abs(sub - med)))
    return max(mad_sig, float(bkg.globalrms), 1e-6)


def _calibrate_single_frame(path: Path, calibration_dir: Path | None) -> tuple[np.ndarray, bool]:
    """Load one frame and calibrate raw Bayer before debayering if masters match."""
    loaded = load_image(path)
    if calibration_dir is not None:
        cal: CalibrationResult = calibrate_frame(loaded, calibration_dir=calibration_dir)
        if cal.applied and cal.calibrated_rgb is not None:
            return cal.calibrated_rgb.astype(np.float32, copy=False), True
    return loaded.original.astype(np.float32, copy=True), False


def _ensure_rgb_shape(arr: np.ndarray) -> np.ndarray:
    """Promote 2D monochrome array to 3-channel view/array so all stacking logic is uniform."""
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=2)
    return arr[:, :, :3]


def _scale_and_sky_match_to_ref(
    img_rgb: np.ndarray,
    valid_mask: np.ndarray,
    ref_medians: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Apply multiplicative flux scale and additive sky offset to match reference frame."""
    out = img_rgb.copy()
    for c in range(3):
        vals = out[:, :, c][valid_mask]
        if vals.size > 0:
            med_c = float(np.median(vals))
            out[:, :, c] = np.clip((out[:, :, c] - med_c) * float(scale) + float(ref_medians[c]), 0.0, 1.0)
    return out


def _estimate_photometric_scale(
    aligned_rgb: np.ndarray,
    valid_mask: np.ndarray,
    ref_bright_xy: np.ndarray,
    ref_bright_flux: np.ndarray,
) -> float:
    """Measure multiplicative transparency scale relative to reference using bright stars."""
    if len(ref_bright_xy) < 5:
        return 1.0
    lum = np.ascontiguousarray(to_luminance(aligned_rgb), dtype=np.float32)
    h, w = lum.shape
    sub, _, _ = subtract_common_background(lum)
    # Keep stars fully inside valid overlap with 5 px margin
    ix = np.clip(np.round(ref_bright_xy[:, 0]).astype(np.int32), 0, w - 1)
    iy = np.clip(np.round(ref_bright_xy[:, 1]).astype(np.int32), 0, h - 1)
    inside = (ix >= 6) & (ix < w - 6) & (iy >= 6) & (iy < h - 6) & valid_mask[iy, ix]
    if int(np.count_nonzero(inside)) < 5:
        return 1.0
    xs = ref_bright_xy[inside, 0].astype(np.float64)
    ys = ref_bright_xy[inside, 1].astype(np.float64)
    rflux = ref_bright_flux[inside]
    aflux, _, _ = sep.sum_circle(sub, xs, ys, 4.0, subpix=5)
    ok = np.isfinite(aflux) & (aflux > 1e-4)
    if int(np.count_nonzero(ok)) < 5:
        return 1.0
    scale = float(np.median(rflux[ok] / aflux[ok]))
    if not np.isfinite(scale):
        return 1.0
    return float(np.clip(scale, 0.75, 1.35))


def _compute_coverage_crop_box(coverage: np.ndarray, min_frames: int) -> tuple[int, int, int, int]:
    """Find largest rectangular bounding crop covered by >= min_frames exposures."""
    h, w = coverage.shape
    mask = coverage >= min_frames
    if not np.any(mask):
        return 0, h, 0, w
    # Iteratively trim rows/cols that have < 100% coverage so every pixel inside meets >= min_frames
    y0, y1, x0, x1 = 0, h, 0, w
    ys_any, xs_any = np.where(mask)
    y0, y1 = int(ys_any.min()), int(ys_any.max()) + 1
    x0, x1 = int(xs_any.min()), int(xs_any.max()) + 1
    while y0 < y1 and x0 < x1:
        sub = mask[y0:y1, x0:x1]
        if bool(np.all(sub)):
            break
        top_bad = int(np.count_nonzero(~sub[0, :]))
        bot_bad = int(np.count_nonzero(~sub[-1, :]))
        left_bad = int(np.count_nonzero(~sub[:, 0]))
        right_bad = int(np.count_nonzero(~sub[:, -1]))
        # Prefer trimming whichever outer edge has the highest fraction of uncovered pixels
        fractions = [
            (top_bad / max(1, x1 - x0), "top"),
            (bot_bad / max(1, x1 - x0), "bot"),
            (left_bad / max(1, y1 - y0), "left"),
            (right_bad / max(1, y1 - y0), "right"),
        ]
        _, side = max(fractions, key=lambda t: t[0])
        if side == "top":
            y0 += 1
        elif side == "bot":
            y1 -= 1
        elif side == "left":
            x0 += 1
        else:
            x1 -= 1
    if y1 <= y0 or x1 <= x0:
        return 0, h, 0, w
    return y0, y1, x0, x1


def _build_star_wing_footprint(ref_lum: np.ndarray, ref_bg_sigma: float) -> np.ndarray:
    """
    Build a boolean mask covering full star cores and outer PSF wings (sep 1.5-sigma
    segmentation dilated 3 px) so seeing variations do not clip outer star flux,
    while excluding thin long satellite trails (elongation a/b > 6 and npix > 200).
    """
    h, w = ref_lum.shape
    sub, rms, _ = subtract_common_background(ref_lum)
    err = max(float(rms), float(ref_bg_sigma), 1e-6)
    sep.set_extract_pixstack(max(500000, h * w // 3))
    sep.set_sub_object_limit(100000)
    objs, segmap = sep.extract(
        np.ascontiguousarray(sub, dtype=np.float32),
        thresh=1.5,
        err=err,
        minarea=5,
        deblend_cont=1.0,
        segmentation_map=True,
    )
    clean_seg = segmap.copy()
    for idx_obj, obj in enumerate(objs, start=1):
        elong = float(obj["a"]) / max(float(obj["b"]), 0.5)
        if elong > 6.0 and int(obj["npix"]) > 200:
            clean_seg[segmap == idx_obj] = 0
    mask_u8 = (clean_seg > 0).astype(np.uint8) * 255
    mask_u8 = cv2.dilate(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return mask_u8 > 0


def stack_frames(
    input_dir: str | Path,
    calibration_dir: str | Path | None = None,
    kappa: float = 3.5,
    max_iters: int = 3,
    tile_size: int = 128,
    min_coverage_frac: float = 0.80,
    output_fits_path: str | Path | None = None,
    rejection_map_npy_path: str | Path | None = None,
    aligned_cube_out: np.ndarray | None = None,
    track_frame_rejection: str | None = None,
) -> StackResult:
    """
    Calibrate, align via astroalign, and sigma-clip combine a folder of LIGHT frames.

    If `aligned_cube_out` is provided, writes the sky-matched aligned stack cube
    `(N, H, W, 3)` into it (can be a disk memmap) for downstream stacking audit.
    Note that if `aligned_filenames` ends up shorter than total frames, only the
    leading `frames_used` slices of `aligned_cube_out` are populated.
    """
    t0 = time.perf_counter()
    folder = Path(input_dir)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")

    frame_paths = sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in SUPPORTED_STACK_EXTENSIONS
    )
    if len(frame_paths) < 2:
        raise ValueError(f"Need at least 2 frames to stack; found {len(frame_paths)} in {folder}")

    cal_path = Path(calibration_dir) if calibration_dir is not None else None

    # Pass 1: Calibrate frames sequentially to pick reference frame = most detected stars
    ref_idx = 0
    ref_stars_count = -1
    ref_fwhm = 0.0
    ref_img_rgb: np.ndarray | None = None
    ref_shape: tuple[int, int] | None = None
    ref_bg_sigma = 0.0

    for idx, fpath in enumerate(frame_paths):
        img_raw, _ = _calibrate_single_frame(fpath, cal_path)
        img_rgb = _ensure_rgb_shape(img_raw)
        h, w = img_rgb.shape[:2]
        if ref_shape is None:
            ref_shape = (h, w)
        if (h, w) != ref_shape:
            continue
        n_stars, fwhm, _ = _measure_stars_and_fwhm(img_rgb)
        if n_stars > ref_stars_count:
            ref_stars_count = n_stars
            ref_fwhm = fwhm
            ref_idx = idx
            ref_img_rgb = img_rgb

    if ref_img_rgb is None or ref_shape is None or ref_stars_count < 3:
        raise ValueError("Could not find a suitable reference frame with >= 3 stars for alignment.")

    ref_h, ref_w = ref_shape
    ref_path = frame_paths[ref_idx]
    ref_lum = np.ascontiguousarray(to_luminance(ref_img_rgb), dtype=np.float32)
    ref_medians = np.array(
        [float(np.median(ref_img_rgb[:, :, c])) for c in range(3)],
        dtype=np.float32,
    )
    ref_bg_sigma = _estimate_bg_sigma(ref_img_rgb)
    star_footprint = _build_star_wing_footprint(ref_lum, ref_bg_sigma)

    ref_det = detect_stars(ref_img_rgb)
    if len(ref_det.x) > 0:
        ix_r = np.clip(np.round(ref_det.x).astype(np.int32), 0, ref_w - 1)
        iy_r = np.clip(np.round(ref_det.y).astype(np.int32), 0, ref_h - 1)
        peaks_r = ref_lum[iy_r, ix_r]
        good_r = (peaks_r < 0.70) & (ref_det.raw_npix >= 10)
        if np.any(good_r):
            order_r = np.argsort(ref_det.flux[good_r])[::-1][:80]
            ref_bright_xy = np.column_stack([ref_det.x[good_r][order_r], ref_det.y[good_r][order_r]])
            ref_bright_flux = ref_det.flux[good_r][order_r].astype(np.float64)
        else:
            ref_bright_xy = np.zeros((0, 2), dtype=np.float32)
            ref_bright_flux = np.zeros(0, dtype=np.float64)
    else:
        ref_bright_xy = np.zeros((0, 2), dtype=np.float32)
        ref_bright_flux = np.zeros(0, dtype=np.float64)

    # Pass 2: Calibrate, align, and normalize (scale + offset) every frame into memmap
    skipped: list[SkippedFrame] = []
    aligned_names: list[str] = []
    frame_scales: list[float] = []
    cal_applied_count = 0

    with tempfile.TemporaryDirectory(prefix="truesky_stack_") as tmpdir:
        if aligned_cube_out is not None:
            cube_mm = aligned_cube_out
        else:
            cube_path = Path(tmpdir) / "aligned_cube.dat"
            cube_mm = np.memmap(
                cube_path,
                dtype=np.float32,
                mode="w+",
                shape=(len(frame_paths), ref_h, ref_w, 3),
            )
        n_used = 0

        for idx, fpath in enumerate(frame_paths):
            try:
                img_raw, was_cal = _calibrate_single_frame(fpath, cal_path)
                img_rgb = _ensure_rgb_shape(img_raw)
                del img_raw
                if img_rgb.shape[:2] != (ref_h, ref_w):
                    skipped.append(
                        SkippedFrame(
                            fpath.name,
                            f"Shape mismatch {img_rgb.shape[:2]} vs reference {(ref_h, ref_w)}",
                        )
                    )
                    continue

                if was_cal:
                    cal_applied_count += 1

                if idx == ref_idx:
                    aligned_rgb = img_rgb.astype(np.float32, copy=True)
                    frame_scales.append(1.0)
                else:
                    src_lum = np.ascontiguousarray(to_luminance(img_rgb), dtype=np.float32)
                    tform, (src_pts, _) = aa.find_transform(
                        src_lum,
                        ref_lum,
                        detection_sigma=5.0,
                        min_area=5,
                        max_control_points=50,
                    )
                    del src_lum
                    scale = float(getattr(tform, "scale", 1.0))
                    if len(src_pts) < 3 or abs(scale - 1.0) > 0.08:
                        skipped.append(
                            SkippedFrame(
                                fpath.name,
                                f"Unreliable transform (matches={len(src_pts)}, scale={scale:.3f})",
                            )
                        )
                        continue

                    warp_m = np.asarray(tform.params[:2, :], dtype=np.float64)
                    # Warp float32 image cleanly with zero-padded border, then track exact overlap
                    # with a nearest-neighbor binary mask eroded by 1 px so edge interpolation stays pure.
                    aligned_rgb = cv2.warpAffine(
                        np.ascontiguousarray(img_rgb, dtype=np.float32),
                        warp_m,
                        (ref_w, ref_h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0.0, 0.0, 0.0),
                    ).astype(np.float32, copy=False)
                    ones_u8 = np.full((ref_h, ref_w), 255, dtype=np.uint8)
                    warped_u8 = cv2.warpAffine(
                        ones_u8,
                        warp_m,
                        (ref_w, ref_h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    eroded_u8 = cv2.erode(warped_u8, np.ones((3, 3), dtype=np.uint8))
                    valid_mask = eroded_u8 > 0
                    footprint = ~valid_mask
                    if float(np.mean(valid_mask)) < 0.25:
                        skipped.append(
                            SkippedFrame(fpath.name, "Insufficient overlap with reference (<25%)")
                        )
                        continue
                    flux_scale = _estimate_photometric_scale(
                        aligned_rgb,
                        valid_mask,
                        ref_bright_xy,
                        ref_bright_flux,
                    )
                    aligned_rgb = _scale_and_sky_match_to_ref(
                        aligned_rgb,
                        valid_mask,
                        ref_medians,
                        scale=flux_scale,
                    )
                    aligned_rgb[footprint, :] = np.nan
                    frame_scales.append(round(flux_scale, 4))

                cube_mm[n_used] = aligned_rgb
                aligned_names.append(fpath.name)
                n_used += 1
                del aligned_rgb, img_rgb
            except Exception as exc:
                skipped.append(SkippedFrame(fpath.name, f"Alignment failed ({exc})"))
            gc.collect()

        cube_mm.flush()
        if n_used < 2:
            raise ValueError(
                f"Too few frames aligned successfully ({n_used}/{len(frame_paths)}). Skipped: {skipped}"
            )

        # Pass 3: Tiled iterative sigma-clipped mean (default kappa = 3.5) with full star-wing PSF guard
        stacked = np.zeros((ref_h, ref_w, 3), dtype=np.float32)
        rejection_map = np.zeros((ref_h, ref_w), dtype=np.uint16)
        coverage = np.zeros((ref_h, ref_w), dtype=np.uint16)
        tracked_idx: int | None = None
        if track_frame_rejection is not None:
            for a_i, a_name in enumerate(aligned_names):
                if track_frame_rejection in a_name:
                    tracked_idx = a_i
                    break
        tracked_rej_mask = (
            np.zeros((ref_h, ref_w), dtype=bool) if tracked_idx is not None else None
        )

        for y0 in range(0, ref_h, tile_size):
            y1 = min(ref_h, y0 + tile_size)
            for x0 in range(0, ref_w, tile_size):
                x1 = min(ref_w, x0 + tile_size)
                # Shape (n_used, th, tw, 3) -> ~8 MB per 128x128 tile
                tile = np.array(cube_mm[:n_used, y0:y1, x0:x1, :], dtype=np.float32)
                finite_mask = ~np.isnan(tile[:, :, :, 0])  # (n_used, th, tw)
                coverage[y0:y1, x0:x1] = np.sum(finite_mask, axis=0).astype(np.uint16)
                valid = finite_mask.copy()
                has_nans = not bool(np.all(finite_mask))
                tile_star_fp = star_footprint[y0:y1, x0:x1]

                for it in range(max_iters):
                    if it == 0:
                        if not has_nans and bool(np.all(valid)):
                            center = np.median(tile, axis=0)
                            mad = np.median(np.abs(tile - center[None, :, :, :]), axis=0)
                        else:
                            with np.errstate(all="ignore"):
                                work = np.where(valid[:, :, :, None], tile, np.nan)
                                center = np.nanmedian(work, axis=0)
                                mad = np.nanmedian(np.abs(work - center[None, :, :, :]), axis=0)
                        sigma = np.maximum(np.maximum(1.4826 * mad, ref_bg_sigma), 1e-6)
                    else:
                        if not has_nans and bool(np.all(valid)):
                            center = np.mean(tile, axis=0)
                            pix_sig = np.std(tile, axis=0)
                        else:
                            with np.errstate(all="ignore"):
                                work = np.where(valid[:, :, :, None], tile, np.nan)
                                center = np.nanmean(work, axis=0)
                                pix_sig = np.nanstd(work, axis=0)
                        sigma = np.maximum(np.maximum(pix_sig, ref_bg_sigma), 1e-6)

                    # Widen PSF guard across the full sep star/wing footprint (1.5σ dilated 3 px)
                    above_sky = np.maximum(center - ref_medians[None, None, :], 0.0)
                    star_wing_tol = np.maximum(
                        np.maximum(5.0 * sigma, kappa * sigma),
                        0.35 * above_sky,
                    )
                    tol = np.where(
                        tile_star_fp[:, :, None],
                        star_wing_tol,
                        kappa * sigma,
                    )
                    outlier = np.abs(tile - center[None, :, :, :]) > tol[None, :, :, :]
                    any_ch_outlier = np.any(outlier, axis=3)
                    new_valid = valid & (~any_ch_outlier)

                    # Always keep at least 1 valid sample wherever the pixel overlapped >=1 frame
                    kept_count = np.sum(new_valid, axis=0)
                    fallback = (kept_count == 0) & np.any(finite_mask, axis=0)
                    if np.any(fallback):
                        new_valid[:, fallback] = valid[:, fallback]

                    if np.array_equal(new_valid, valid):
                        break
                    valid = new_valid

                with np.errstate(all="ignore"):
                    final_work = np.where(valid[:, :, :, None], tile, np.nan)
                    tile_mean = np.nanmean(final_work, axis=0)
                tile_mean = np.where(np.isnan(tile_mean), 0.0, tile_mean)
                stacked[y0:y1, x0:x1, :] = np.clip(tile_mean, 0.0, 1.0).astype(np.float32)

                rejected_here = np.sum(finite_mask & (~valid), axis=0)
                rejection_map[y0:y1, x0:x1] = rejected_here.astype(np.uint16)
                if tracked_rej_mask is not None and tracked_idx is not None:
                    tracked_rej_mask[y0:y1, x0:x1] = finite_mask[tracked_idx] & (~valid[tracked_idx])

    if aligned_cube_out is None:
        del cube_mm  # Close memmap cleanly before tempdir cleanup

    # Crop borders to pixels covered by >= 80% of frames so edge artifacts disappear
    min_cov_frames = max(1, int(np.ceil(float(min_coverage_frac) * float(n_used))))
    cy0, cy1, cx0, cx1 = _compute_coverage_crop_box(coverage, min_cov_frames)
    stacked = np.ascontiguousarray(stacked[cy0:cy1, cx0:cx1, :], dtype=np.float32)
    rejection_map = np.ascontiguousarray(rejection_map[cy0:cy1, cx0:cx1], dtype=np.uint16)
    ref_cropped = np.ascontiguousarray(ref_img_rgb[cy0:cy1, cx0:cx1, :], dtype=np.float32)
    tracked_cropped = (
        np.ascontiguousarray(tracked_rej_mask[cy0:cy1, cx0:cx1], dtype=bool)
        if tracked_rej_mask is not None
        else None
    )
    total_valid_samples = int(np.sum(coverage[cy0:cy1, cx0:cx1]))
    crop_bg_sigma = _estimate_bg_sigma(ref_cropped)

    stack_bg_sigma = _estimate_bg_sigma(stacked)
    noise_factor = round(crop_bg_sigma / max(stack_bg_sigma, 1e-7), 2)

    if output_fits_path is not None:
        out_p = Path(output_fits_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fits_cube = np.transpose(stacked, (2, 0, 1)).astype(np.float32)
        hdr = fits.Header()
        hdr["OBJECT"] = "TrueSky Stack"
        hdr["NFRAMES"] = n_used
        hdr["REFFRAME"] = ref_path.name
        fits.writeto(out_p, fits_cube, header=hdr, overwrite=True)

    if rejection_map_npy_path is not None:
        rej_p = Path(rejection_map_npy_path)
        rej_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(rej_p, rejection_map)

    elapsed = round(time.perf_counter() - t0, 2)
    return StackResult(
        stacked_image=stacked,
        rejection_map=rejection_map,
        reference_image=ref_cropped,
        reference_filename=ref_path.name,
        reference_star_count=ref_stars_count,
        reference_fwhm_px=ref_fwhm,
        frames_total=len(frame_paths),
        frames_used=n_used,
        frames_skipped=len(skipped),
        skipped_frames=skipped,
        aligned_filenames=aligned_names,
        total_rejected_pixels=int(np.sum(rejection_map)),
        pixels_with_any_rejection=int(np.count_nonzero(rejection_map > 0)),
        noise_sigma_single=round(crop_bg_sigma, 6),
        noise_sigma_stack=round(stack_bg_sigma, 6),
        noise_improvement_factor=noise_factor,
        elapsed_seconds=elapsed,
        peak_ram_mb=_get_peak_ram_mb(),
        calibration_applied_count=cal_applied_count,
        crop_box=(cy0, cy1, cx0, cx1),
        min_coverage_frames=min_cov_frames,
        total_valid_samples=total_valid_samples,
        frame_scales=frame_scales,
        tracked_frame_rejection_mask=tracked_cropped,
    )
