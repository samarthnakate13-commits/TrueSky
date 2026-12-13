"""
Multi-frame stacking audit for TrueSky.

Verifies that every star detected in a stacked image is physically supported by
the individual aligned frames rather than a stacking artifact. Runs local
sky-subtracted forced aperture photometry (`bkgann=(8, 14)`) at each star's
position across all aligned frames and marks a star "confirmed" only when it has
valid data in at least 80% of frames (32/40 for a 40-frame stack) and its mean
flux exceeds 3 x its standard error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np
import sep

from truesky.backend.pipeline.loader import to_luminance
from .stars import DetectedStars, detect_stars


@dataclass
class StackFlaggedStar:
    """A stacked detection lacking > 3 x standard-error support across individual frames."""

    x: float
    y: float
    stack_flux: float
    mean_frame_flux: float
    stderr: float
    snr: float
    n_valid_frames: int
    reason: str = "not supported by the individual frames"


@dataclass
class StackAuditResult:
    """Verification report checking stacked star detections against all aligned frames."""

    ref_star_count: int
    stack_star_count: int
    confirmed_count: int
    flagged_count: int
    confirmed_pct: float
    flagged_stars: list[StackFlaggedStar] = field(default_factory=list)


def measure_forced_frame_support(
    xs: np.ndarray,
    ys: np.ndarray,
    aligned_cube: np.ndarray,
    n_aligned: int,
    stack_fluxes: np.ndarray | None = None,
    aperture_radius: float = 4.0,
    bkgann: tuple[float, float] = (8.0, 14.0),
    min_valid_frac: float = 0.80,
) -> tuple[int, list[StackFlaggedStar]]:
    """
    Measure per-frame local-sky-subtracted forced flux at (xs, ys) across all
    aligned frames and return (confirmed_count, flagged_stars).
    Requires valid coverage in at least ceil(min_valid_frac * n_aligned) frames
    (e.g. >= 32 of 40) and mean_frame_flux > 3 * stderr.
    """
    n_pts = int(len(xs))
    if n_pts == 0:
        return 0, []

    xs_f = np.asarray(xs, dtype=np.float64)
    ys_f = np.asarray(ys, dtype=np.float64)
    flux_matrix = np.full((n_aligned, n_pts), np.nan, dtype=np.float64)

    sample_lum = to_luminance(aligned_cube[0])
    h, w = sample_lum.shape
    ix_coords = np.clip(np.round(xs_f).astype(np.int32), 0, w - 1)
    iy_coords = np.clip(np.round(ys_f).astype(np.int32), 0, h - 1)
    min_valid_frames = max(2, int(math.ceil(float(min_valid_frac) * float(n_aligned))))

    for i in range(n_aligned):
        lum_i = to_luminance(aligned_cube[i]).astype(np.float32, copy=False)
        invalid_px = np.isnan(lum_i)
        if np.any(invalid_px):
            fill_val = float(np.nanmedian(lum_i)) if not np.all(invalid_px) else 0.0
            lum_clean = np.ascontiguousarray(np.where(invalid_px, fill_val, lum_i), dtype=np.float32)
        else:
            lum_clean = np.ascontiguousarray(lum_i, dtype=np.float32)

        forced_flux, _, _flags = sep.sum_circle(
            lum_clean,
            xs_f,
            ys_f,
            aperture_radius,
            bkgann=bkgann,
            subpix=5,
        )

        # Exclude frames where the coordinate center falls on an unaligned/NaN warp border
        if np.any(invalid_px):
            for k in range(n_pts):
                if invalid_px[iy_coords[k], ix_coords[k]]:
                    forced_flux[k] = np.nan

        flux_matrix[i, :] = forced_flux

    confirmed = 0
    flagged: list[StackFlaggedStar] = []

    for k in range(n_pts):
        col = flux_matrix[:, k]
        valid_vals = col[np.isfinite(col)]
        n_val = int(valid_vals.size)
        s_flux = float(stack_fluxes[k]) if stack_fluxes is not None else 0.0
        if n_val < min_valid_frames:
            flagged.append(
                StackFlaggedStar(
                    x=float(xs_f[k]),
                    y=float(ys_f[k]),
                    stack_flux=s_flux,
                    mean_frame_flux=float(np.mean(valid_vals)) if n_val > 0 else 0.0,
                    stderr=float("inf"),
                    snr=0.0,
                    n_valid_frames=n_val,
                )
            )
            continue

        mean_f = float(np.mean(valid_vals))
        std_f = float(np.std(valid_vals, ddof=1))
        stderr = std_f / float(np.sqrt(n_val))
        if stderr <= 1e-12:
            is_supported = mean_f > 0.0
            snr = float("inf") if is_supported else 0.0
        else:
            snr = mean_f / stderr
            is_supported = mean_f > 3.0 * stderr

        if is_supported:
            confirmed += 1
        else:
            flagged.append(
                StackFlaggedStar(
                    x=float(xs_f[k]),
                    y=float(ys_f[k]),
                    stack_flux=s_flux,
                    mean_frame_flux=round(mean_f, 4),
                    stderr=round(stderr, 4),
                    snr=round(snr, 2),
                    n_valid_frames=n_val,
                )
            )

    return confirmed, flagged


def audit_stacked_stars(
    stacked_image: np.ndarray,
    aligned_cube: np.ndarray,
    n_aligned: int,
    ref_star_count: int,
    aperture_radius: float = 4.0,
    bkgann: tuple[float, float] = (8.0, 14.0),
    min_valid_frac: float = 0.80,
) -> StackAuditResult:
    """
    Detect stars in the final stacked image, perform local-sky-subtracted forced
    photometry at the same pixel coordinates across aligned frames, and verify
    that each star has valid data in >= 80% of frames and mean flux > 3 * stderr.
    """
    stack_stars: DetectedStars = detect_stars(stacked_image)
    n_stars = int(len(stack_stars.x))
    if n_stars == 0:
        return StackAuditResult(
            ref_star_count=ref_star_count,
            stack_star_count=0,
            confirmed_count=0,
            flagged_count=0,
            confirmed_pct=100.0,
            flagged_stars=[],
        )

    confirmed, flagged = measure_forced_frame_support(
        xs=stack_stars.x,
        ys=stack_stars.y,
        aligned_cube=aligned_cube,
        n_aligned=n_aligned,
        stack_fluxes=stack_stars.flux,
        aperture_radius=aperture_radius,
        bkgann=bkgann,
        min_valid_frac=min_valid_frac,
    )

    confirmed_pct = round(100.0 * float(confirmed) / float(n_stars), 2)
    return StackAuditResult(
        ref_star_count=ref_star_count,
        stack_star_count=n_stars,
        confirmed_count=confirmed,
        flagged_count=len(flagged),
        confirmed_pct=confirmed_pct,
        flagged_stars=flagged,
    )
