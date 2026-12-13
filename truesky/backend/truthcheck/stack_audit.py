"""
Multi-frame stacking audit for TrueSky.

Verifies that every star detected in a stacked image is physically supported by
the individual aligned frames rather than a stacking artifact. Runs forced
aperture photometry at each stack-star position across all aligned frames and
marks a star "confirmed" only when its mean flux exceeds 3 x its standard error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import sep

from truesky.backend.pipeline.loader import to_luminance
from .stars import DetectedStars, detect_stars, subtract_common_background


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


def audit_stacked_stars(
    stacked_image: np.ndarray,
    aligned_cube: np.ndarray,
    n_aligned: int,
    ref_star_count: int,
    aperture_radius: float = 4.0,
) -> StackAuditResult:
    """
    Detect stars in the final stacked image, perform forced photometry at the
    same pixel coordinates in all `n_aligned` aligned frames, and verify that
    each star's mean flux across frames exceeds 3 * stderr.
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

    xs = stack_stars.x.astype(np.float64)
    ys = stack_stars.y.astype(np.float64)
    flux_matrix = np.full((n_aligned, n_stars), np.nan, dtype=np.float64)

    h, w = to_luminance(stacked_image).shape
    ix_coords = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    iy_coords = np.clip(np.round(ys).astype(np.int32), 0, h - 1)

    for i in range(n_aligned):
        lum_i = to_luminance(aligned_cube[i]).astype(np.float32, copy=False)
        invalid_px = np.isnan(lum_i)
        if np.any(invalid_px):
            fill_val = float(np.nanmedian(lum_i)) if not np.all(invalid_px) else 0.0
            lum_clean = np.where(invalid_px, fill_val, lum_i).astype(np.float32)
        else:
            lum_clean = lum_i

        data_sub_i, _, _ = subtract_common_background(lum_clean)
        forced_flux, _, _flags = sep.sum_circle(
            data_sub_i,
            xs,
            ys,
            aperture_radius,
            subpix=5,
        )

        # Exclude only frames where the star center falls on an unaligned/NaN warp border
        if np.any(invalid_px):
            for k in range(n_stars):
                if invalid_px[iy_coords[k], ix_coords[k]]:
                    forced_flux[k] = np.nan

        flux_matrix[i, :] = forced_flux

    confirmed = 0
    flagged: list[StackFlaggedStar] = []

    for k in range(n_stars):
        col = flux_matrix[:, k]
        valid_vals = col[np.isfinite(col)]
        n_val = int(valid_vals.size)
        if n_val < 2:
            flagged.append(
                StackFlaggedStar(
                    x=float(xs[k]),
                    y=float(ys[k]),
                    stack_flux=float(stack_stars.flux[k]),
                    mean_frame_flux=float(np.mean(valid_vals)) if n_val == 1 else 0.0,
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
                    x=float(xs[k]),
                    y=float(ys[k]),
                    stack_flux=float(stack_stars.flux[k]),
                    mean_frame_flux=round(mean_f, 4),
                    stderr=round(stderr, 4),
                    snr=round(snr, 2),
                    n_valid_frames=n_val,
                )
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
