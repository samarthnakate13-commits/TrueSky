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
from truesky.backend.truthcheck.stars import detect_stars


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


def _sky_match_to_ref(
    img_rgb: np.ndarray,
    valid_mask: np.ndarray,
    ref_medians: np.ndarray,
) -> np.ndarray:
    """Shift each channel additively so changing sky brightness matches reference before clipping."""
    out = img_rgb.copy()
    for c in range(3):
        vals = out[:, :, c][valid_mask]
        if vals.size > 0:
            med_c = float(np.median(vals))
            out[:, :, c] = np.clip(out[:, :, c] + (float(ref_medians[c]) - med_c), 0.0, 1.0)
    return out


def stack_frames(
    input_dir: str | Path,
    calibration_dir: str | Path | None = None,
    kappa: float = 3.0,
    max_iters: int = 3,
    tile_size: int = 256,
    output_fits_path: str | Path | None = None,
    rejection_map_npy_path: str | Path | None = None,
    aligned_cube_out: np.ndarray | None = None,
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

    # Pass 2: Calibrate and align every frame into a disk-backed float32 memmap (low RAM)
    skipped: list[SkippedFrame] = []
    aligned_names: list[str] = []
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
                    aligned_rgb = _sky_match_to_ref(aligned_rgb, valid_mask, ref_medians)
                    aligned_rgb[footprint, :] = np.nan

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

        # Pass 3: Tiled iterative sigma-clipped mean (kappa = 3)
        stacked = np.zeros((ref_h, ref_w, 3), dtype=np.float32)
        rejection_map = np.zeros((ref_h, ref_w), dtype=np.uint16)

        for y0 in range(0, ref_h, tile_size):
            y1 = min(ref_h, y0 + tile_size)
            for x0 in range(0, ref_w, tile_size):
                x1 = min(ref_w, x0 + tile_size)
                # Shape (n_used, th, tw, 3) -> ~30 MB per tile
                tile = np.array(cube_mm[:n_used, y0:y1, x0:x1, :], dtype=np.float32)
                finite_mask = ~np.isnan(tile[:, :, :, 0])  # (n_used, th, tw)
                valid = finite_mask.copy()
                has_nans = not bool(np.all(finite_mask))

                for it in range(max_iters):
                    if it == 0:
                        # Robust MAD sigma on iter 1 prevents trails from inflating std;
                        # floor by global reference background sigma so tiles stay seamless.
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

                    outlier = np.abs(tile - center[None, :, :, :]) > (kappa * sigma[None, :, :, :])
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

    if aligned_cube_out is None:
        del cube_mm  # Close memmap cleanly before tempdir cleanup

    stack_bg_sigma = _estimate_bg_sigma(stacked)
    noise_factor = round(ref_bg_sigma / max(stack_bg_sigma, 1e-7), 2)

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
        reference_image=ref_img_rgb,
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
        noise_sigma_single=round(ref_bg_sigma, 6),
        noise_sigma_stack=round(stack_bg_sigma, 6),
        noise_improvement_factor=noise_factor,
        elapsed_seconds=elapsed,
        peak_ram_mb=_get_peak_ram_mb(),
        calibration_applied_count=cal_applied_count,
    )
