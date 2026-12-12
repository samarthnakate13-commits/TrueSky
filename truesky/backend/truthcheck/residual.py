"""
Residual ("what we removed") verifier for TrueSky Truth Check.

Checks two failure modes on the removed signal outside trail and hot-pixel masks:
  1. Star-shaped residual: runs sep.extract at 5 x before_stars.global_rms (minarea=5)
     on (before - after - background_removed) to catch accidentally removed stars.
  2. Extended signal residual: fits and removes a 2D sky plane from (before - after),
     smooths with a 15 px Gaussian, and flags regions > 3 sigma of that smoothed map
     that overlap real sources in the before image (catching galaxy halos eaten by
     background subtraction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np
import sep

from truesky.backend.pipeline.loader import to_luminance


@dataclass
class RemovedSource:
    """A star-shaped source detected inside the non-background residual."""

    x: float
    y: float
    flux: float
    size: float


@dataclass
class ExtendedRemovedRegion:
    """An extended region (e.g., galaxy halo) detected in the 15 px smoothed removed map."""

    x: float
    y: float
    area_px: int
    peak_sigma: float


@dataclass
class ResidualResult:
    """Output of the 'what we removed' residual check."""

    residual_map: np.ndarray            # 2D float32 non-background removed image
    removed_sources: list[RemovedSource]
    removed_star_count: int
    smooth_fraction: float              # Fraction of removed energy that is smooth sky glow
    noise_fraction: float               # Fraction of removed energy that is random noise
    structured_fraction: float          # Fraction of removed energy that is star-shaped signal
    extended_signal_regions: list[ExtendedRemovedRegion] = field(default_factory=list)
    extended_signal_count: int = 0


def _fit_2d_plane(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fit a linear 2D plane (a*x + b*y + c) to valid pixels via subsampled least squares."""
    h, w = arr.shape
    step = max(1, min(h, w) // 128)
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    sub_v = valid_mask[0:h:step, 0:w:step]
    sub_z = arr[0:h:step, 0:w:step]
    if np.count_nonzero(sub_v) < 20:
        return np.full_like(arr, float(np.median(arr)))
    xv = (xs[sub_v].astype(np.float64) / max(w - 1, 1))
    yv = (ys[sub_v].astype(np.float64) / max(h - 1, 1))
    zv = sub_z[sub_v].astype(np.float64)
    # Robustly clip top/bottom 5% outliers before fitting the sky plane
    lo, hi = np.percentile(zv, [5.0, 95.0])
    keep = (zv >= lo) & (zv <= hi)
    if np.count_nonzero(keep) >= 12:
        xv, yv, zv = xv[keep], yv[keep], zv[keep]
    design = np.column_stack([xv, yv, np.ones_like(xv)])
    coeffs, _, _, _ = np.linalg.lstsq(design, zv, rcond=None)
    gy, gx = np.mgrid[0:h, 0:w]
    plane = (
        coeffs[0] * (gx.astype(np.float32) / max(w - 1, 1))
        + coeffs[1] * (gy.astype(np.float32) / max(h - 1, 1))
        + coeffs[2]
    )
    return plane.astype(np.float32)


def _detect_extended_signal_loss(
    before_lum: np.ndarray,
    after_lum: np.ndarray,
    exclude: np.ndarray,
    before_rms: float | None,
) -> list[ExtendedRemovedRegion]:
    """
    Smooth the total removed image (minus a 2D sky plane so linear gradients
    do not trigger) with a 15 px Gaussian and flag > 3 sigma regions overlapping
    real extended sources in the before image.
    """
    h, w = before_lum.shape
    total_removed = (before_lum - after_lum).astype(np.float32)
    plane = _fit_2d_plane(total_removed, ~exclude)
    local_removed = np.where(exclude, 0.0, total_removed - plane).astype(np.float32)

    smoothed = cv2.GaussianBlur(local_removed, (0, 0), sigmaX=15.0)
    valid_sm = smoothed[~exclude]
    if valid_sm.size < 100:
        return []
    sm_med = float(np.median(valid_sm))
    sm_sigma = max(float(1.4826 * np.median(np.abs(valid_sm - sm_med))), 1e-6)

    # Identify real extended sources in the before image (coarse background + 2 sigma segmap)
    bw = max(64, int(round(w / 6.0)))
    bh = max(64, int(round(h / 6.0)))
    b_bkg = sep.Background(np.ascontiguousarray(before_lum, dtype=np.float32), bw=bw, bh=bh, fw=3, fh=3)
    b_sub = np.ascontiguousarray(before_lum - b_bkg.back(), dtype=np.float32)
    b_rms = float(before_rms) if before_rms is not None and before_rms > 0 else max(float(b_bkg.globalrms), 1e-6)
    sep.set_extract_pixstack(max(500000, h * w // 3))
    sep.set_sub_object_limit(100000)
    _, before_segmap = sep.extract(
        b_sub, thresh=2.0, err=b_rms, minarea=25, deblend_cont=1.0, segmentation_map=True
    )
    before_sources = before_segmap > 0

    excess = smoothed - sm_med
    flagged_bin = ((excess > 3.0 * sm_sigma) & (~exclude)).astype(np.uint8)
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(flagged_bin, connectivity=8)

    regions: list[ExtendedRemovedRegion] = []
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 200:
            continue
        comp_mask = labels == lbl
        overlap_px = int(np.count_nonzero(comp_mask & before_sources))
        if overlap_px < 50:
            continue
        peak_sig = float(np.max(excess[comp_mask]) / sm_sigma)
        cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])
        regions.append(
            ExtendedRemovedRegion(
                x=round(cx, 1),
                y=round(cy, 1),
                area_px=area,
                peak_sigma=round(peak_sig, 2),
            )
        )
    return regions


def analyze_residual(
    original_linear: np.ndarray,
    after_linear: np.ndarray,
    bg_model_lum: np.ndarray,
    pedestal: float,
    before_rms: float | None = None,
    trail_mask: np.ndarray | None = None,
    hot_pixel_mask: np.ndarray | None = None,
) -> ResidualResult:
    """
    Check what was removed from the image outside trail and hot-pixel masks.
    """
    before_lum = to_luminance(original_linear).astype(np.float32)
    after_lum = to_luminance(after_linear).astype(np.float32)
    bg_removed = (bg_model_lum.astype(np.float32) - float(pedestal))

    residual = (before_lum - after_lum) - bg_removed

    h, w = residual.shape
    exclude = np.zeros((h, w), dtype=bool)
    if trail_mask is not None:
        exclude |= trail_mask
    if hot_pixel_mask is not None:
        hp_dilated = cv2.dilate(hot_pixel_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        exclude |= hp_dilated

    residual_clean = np.where(exclude, 0.0, residual).astype(np.float32)
    residual_clean = np.ascontiguousarray(residual_clean, dtype=np.float32)

    valid_vals = residual_clean[~exclude]
    if valid_vals.size < 100:
        valid_vals = residual_clean.ravel()
    nonzero_vals = valid_vals[np.abs(valid_vals) > 1e-7]
    stats_vals = nonzero_vals if nonzero_vals.size >= 100 else valid_vals
    med = float(np.median(stats_vals))
    if before_rms is not None and before_rms > 0:
        rms = float(before_rms)
    else:
        mad_rms = float(1.4826 * np.median(np.abs(stats_vals - med)))
        std_rms = float(np.std(valid_vals))
        rms = max(mad_rms, std_rms * 0.5, 1e-5)

    sep.set_extract_pixstack(max(300000, h * w // 4))
    objects = sep.extract(residual_clean - med, thresh=5.0, err=rms, minarea=5)

    removed_sources: list[RemovedSource] = []
    struct_u8 = np.zeros((h, w), dtype=np.uint8)

    for obj in objects:
        cx = float(obj["x"])
        cy = float(obj["y"])
        ix = int(np.clip(round(cx), 0, w - 1))
        iy = int(np.clip(round(cy), 0, h - 1))
        if exclude[iy, ix]:
            continue
        a_val = float(obj["a"])
        b_val = float(obj["b"])
        size = float(2.0 * np.sqrt(max(a_val * b_val, 0.25)))
        removed_sources.append(
            RemovedSource(
                x=round(cx, 1),
                y=round(cy, 1),
                flux=float(obj["flux"]),
                size=round(size, 2),
            )
        )
        ax1 = max(3, int(round(a_val * 2.5)))
        ax2 = max(3, int(round(b_val * 2.5)))
        angle_deg = float(np.degrees(obj["theta"]))
        cv2.ellipse(struct_u8, (ix, iy), (ax1, ax2), angle_deg, 0, 360, 255, -1)

    structured_mask = (struct_u8 > 0) & (~exclude)

    extended_regions = _detect_extended_signal_loss(
        before_lum=before_lum,
        after_lum=after_lum,
        exclude=exclude,
        before_rms=before_rms,
    )

    valid_mask = ~exclude
    smooth_energy = float(np.sum(np.square(bg_removed[valid_mask], dtype=np.float64)))
    structured_energy = float(np.sum(np.square(residual_clean[structured_mask], dtype=np.float64)))
    noise_mask = valid_mask & (~structured_mask)
    noise_energy = float(np.sum(np.square(residual_clean[noise_mask], dtype=np.float64)))

    total_energy = smooth_energy + noise_energy + structured_energy
    if total_energy <= 1e-12:
        smooth_frac, noise_frac, struct_frac = 0.0, 1.0, 0.0
    else:
        smooth_frac = smooth_energy / total_energy
        noise_frac = noise_energy / total_energy
        struct_frac = structured_energy / total_energy

    return ResidualResult(
        residual_map=residual_clean,
        removed_sources=removed_sources,
        removed_star_count=len(removed_sources),
        smooth_fraction=round(smooth_frac, 4),
        noise_fraction=round(noise_frac, 4),
        structured_fraction=round(struct_frac, 4),
        extended_signal_regions=extended_regions,
        extended_signal_count=len(extended_regions),
    )
