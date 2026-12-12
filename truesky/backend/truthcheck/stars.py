"""
Star detector for TrueSky Truth Check.

Uses one shared background-subtraction function (sep.Background with identical
box size = shape // 16) for both 'before' and 'after' images so detections are
strictly comparable, followed by sep.extract at 5 x global RMS and minarea 5 px.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import sep

from truesky.backend.pipeline.loader import to_luminance


@dataclass
class DetectedStars:
    """Detected star catalog from a linear background-subtracted luminance image."""

    x: np.ndarray              # Shape (N,) pixel x coordinates
    y: np.ndarray              # Shape (N,) pixel y coordinates
    flux: np.ndarray           # Shape (N,) aperture linear flux
    size: np.ndarray           # Shape (N,) characteristic radius (2 * sqrt(a * b))
    a: np.ndarray              # Shape (N,) semi-major RMS axis
    b: np.ndarray              # Shape (N,) semi-minor RMS axis
    theta: np.ndarray          # Shape (N,) orientation in radians
    raw_npix: np.ndarray       # Shape (N,) unfiltered pixels above 3-sigma/20%-peak in 5x5 box
    global_rms: float          # Global sky RMS used for 5-sigma thresholding
    data_sub: np.ndarray       # Background-subtracted luminance used for detection
    bg_method: str             # Exact background estimator name ("sep.Background")
    bg_box_size: tuple[int, int]  # Exact (bh, bw) box size used


def subtract_common_background(
    lum: np.ndarray,
    box_divisor: int = 16,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """
    Subtract smooth 2D sky background using sep.Background with a fixed box-size rule.

    Called identically for both 'before' and 'after' luminance images.
    """
    arr = np.ascontiguousarray(lum, dtype=np.float32)
    h, w = arr.shape
    bh = max(16, int(round(h / float(box_divisor))))
    bw = max(16, int(round(w / float(box_divisor))))
    bkg = sep.Background(arr, bw=bw, bh=bh, fw=3, fh=3)
    data_sub = np.ascontiguousarray(arr - bkg.back(), dtype=np.float32)

    global_rms = float(bkg.globalrms)
    if global_rms <= 1e-7:
        med = float(np.median(data_sub))
        global_rms = float(1.4826 * np.median(np.abs(data_sub - med)))
    global_rms = max(global_rms, 1e-6)
    return data_sub, global_rms, (bh, bw)


def _measure_raw_npix(data_sub: np.ndarray, xs: np.ndarray, ys: np.ndarray, rms: float) -> np.ndarray:
    """Count unfiltered pixels in a 5x5 patch around each detection that are significantly bright."""
    h, w = data_sub.shape
    counts = np.zeros(len(xs), dtype=np.int32)
    for i, (x, y) in enumerate(zip(xs, ys)):
        ix = int(np.clip(round(float(x)), 0, w - 1))
        iy = int(np.clip(round(float(y)), 0, h - 1))
        x0, x1 = max(0, ix - 2), min(w, ix + 3)
        y0, y1 = max(0, iy - 2), min(h, iy + 3)
        patch = data_sub[y0:y1, x0:x1]
        peak = float(np.max(patch))
        thresh = max(3.0 * rms, 0.20 * peak)
        counts[i] = int(np.count_nonzero(patch > thresh))
    return counts


def detect_stars(
    img_linear: np.ndarray,
    thresh_sigma: float = 5.0,
    minarea: int = 5,
    aperture_radius: float = 4.0,
    rms_override: float | None = None,
    box_divisor: int = 16,
) -> DetectedStars:
    """
    Detect stars in a linear image using sep.extract at 5 x global RMS after
    running the identical subtract_common_background function.
    """
    lum = np.ascontiguousarray(to_luminance(img_linear), dtype=np.float32)
    h, w = lum.shape
    data_sub, global_rms, box_size = subtract_common_background(lum, box_divisor=box_divisor)
    err_rms = float(rms_override) if rms_override is not None else global_rms

    sep.set_extract_pixstack(max(300000, h * w // 4))
    objects = sep.extract(data_sub, thresh=thresh_sigma, err=err_rms, minarea=minarea)

    if len(objects) == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        empty_i = np.zeros(0, dtype=np.int32)
        return DetectedStars(
            x=empty_f,
            y=empty_f,
            flux=empty_f,
            size=empty_f,
            a=empty_f,
            b=empty_f,
            theta=empty_f,
            raw_npix=empty_i,
            global_rms=err_rms,
            data_sub=data_sub,
            bg_method="sep.Background",
            bg_box_size=box_size,
        )

    xs = objects["x"].astype(np.float32)
    ys = objects["y"].astype(np.float32)
    a_arr = objects["a"].astype(np.float32)
    b_arr = objects["b"].astype(np.float32)
    theta_arr = objects["theta"].astype(np.float32)

    ap_flux, _, _ = sep.sum_circle(data_sub, xs, ys, aperture_radius, subpix=5)
    flux = np.maximum(ap_flux.astype(np.float32), 1e-8)
    size = (2.0 * np.sqrt(np.maximum(a_arr * b_arr, 0.25))).astype(np.float32)
    raw_npix = _measure_raw_npix(data_sub, xs, ys, err_rms)

    return DetectedStars(
        x=xs,
        y=ys,
        flux=flux,
        size=size,
        a=a_arr,
        b=b_arr,
        theta=theta_arr,
        raw_npix=raw_npix,
        global_rms=err_rms,
        data_sub=data_sub,
        bg_method="sep.Background",
        bg_box_size=box_size,
    )
