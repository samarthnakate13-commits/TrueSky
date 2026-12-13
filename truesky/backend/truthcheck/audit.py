"""
Star-by-star audit comparing before vs. after catalogs for TrueSky.

Reports stars under filled satellite trails (dilated by 3 x median FWHM)
separately ("under satellite trail — cannot verify"), matches remaining stars
within a 2-pixel radius using scipy.spatial.cKDTree, computes median star flux
change %, and excuses unmatched 'before' detections as fixed hot pixels
("hot pixels fixed — not stars") ONLY if they were truly single-pixel
(raw_npix <= 2) in the original image and matched the hot-pixel mask.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .stars import DetectedStars


@dataclass
class StarRecord:
    """Single star entry for reporting and overlay drawing."""

    x: float
    y: float
    flux_before: float | None
    flux_after: float | None
    flux_ratio: float | None
    npix: int
    status: str  # "kept", "removed", "invented", "brightness_changed", "under_trail", "hot_pixel"


@dataclass
class StarAuditResult:
    """Complete before-vs-after star audit counts and lists."""

    before_total: int                  # Auditable stars detected before (excluding trail zone & single-px hot pixels)
    after_total: int                   # Auditable stars detected after (excluding trail zone)
    under_trail_count: int             # Stars under satellite trail (dilated 3xFWHM) — cannot verify
    excused_hot_pixels_count: int      # Single-pixel hot pixels fixed — not stars
    kept_count: int                    # Matched stars (includes brightness_changed subset)
    removed_count: int                 # Real sources in before, missing in after
    invented_count: int                # Sources in after, missing in before
    brightness_changed_count: int      # Matched stars with flux ratio < 0.5 or > 1.5
    median_flux_change_pct: float      # Median |flux_after - flux_before| / flux_before * 100
    trail_dilation_px: int             # Dilation radius (3 x median FWHM) applied to trail mask
    brightness_changed_in_flat_gt20_count: int  # Changed stars where flat_norm correction > 20%
    trail_fragments_excluded: int      # Elongated streak knots inside raw trail mask (not real stars)
    kept_stars: list[StarRecord]
    removed_stars: list[StarRecord]
    invented_stars: list[StarRecord]
    changed_stars: list[StarRecord]
    under_trail_stars: list[StarRecord]
    excused_hot_pixel_stars: list[StarRecord]


def build_trail_verification_mask(
    trail_mask: np.ndarray | None,
    stars: DetectedStars,
) -> tuple[np.ndarray | None, int]:
    """
    Dilate the filled trail mask by 3 x median star FWHM so stars whose PSF wings
    overlapped the Telea inpaint region are reported as 'under satellite trail — cannot verify'.
    """
    if trail_mask is None or not np.any(trail_mask):
        return trail_mask, 0

    if len(stars.a) > 0:
        fwhms = 2.3548 * np.sqrt(np.maximum(stars.a * stars.b, 0.25))
        median_fwhm = float(np.median(fwhms))
    else:
        median_fwhm = 4.0

    radius_px = max(4, int(round(3.0 * median_fwhm)))
    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(trail_mask.astype(np.uint8), kernel) > 0
    return dilated, radius_px


def _split_trail_stars(
    stars: DetectedStars,
    trail_zone_mask: np.ndarray | None,
    raw_trail_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[StarRecord], int]:
    """
    Separate stars whose centers fall inside the dilated trail zone from auditable stars.
    Elongated streak knots (a/b > 1.6) sitting inside the raw trail mask are counted as
    trail_fragments rather than stars under the trail.
    """
    n = len(stars.x)
    if n == 0 or trail_zone_mask is None or not np.any(trail_zone_mask):
        return np.ones(n, dtype=bool), [], 0

    h, w = trail_zone_mask.shape
    ix = np.clip(np.round(stars.x).astype(int), 0, w - 1)
    iy = np.clip(np.round(stars.y).astype(int), 0, h - 1)
    inside = trail_zone_mask[iy, ix]
    in_raw = raw_trail_mask[iy, ix] if raw_trail_mask is not None else inside

    trail_records: list[StarRecord] = []
    fragments = 0
    for i in np.flatnonzero(inside):
        if int(stars.raw_npix[i]) <= 2:
            continue
        elongation = float(stars.a[i]) / max(float(stars.b[i]), 0.1)
        if bool(in_raw[i]) and elongation > 1.6:
            fragments += 1
            continue
        trail_records.append(
            StarRecord(
                x=float(stars.x[i]),
                y=float(stars.y[i]),
                flux_before=float(stars.flux[i]),
                flux_after=None,
                flux_ratio=None,
                npix=int(stars.raw_npix[i]),
                status="under_trail",
            )
        )
    return ~inside, trail_records, fragments


def _is_excused_hot_pixel(
    x: float,
    y: float,
    raw_npix: int,
    hot_pixel_mask: np.ndarray | None,
    max_npix: int = 2,
    radius_px: float = 1.5,
) -> bool:
    """
    Return True if an unmatched 'before' detection matches a fixed hot-pixel mask
    within radius_px and has size at most max_npix (Stage 2 uses 2 px for single pixels;
    Stage 1 allows up to 12 px for debayered 3x3 hot-pixel blobs removed pre-debayer).
    """
    if hot_pixel_mask is None or raw_npix > max_npix:
        return False
    h, w = hot_pixel_mask.shape
    ix = int(np.clip(round(x), 0, w - 1))
    iy = int(np.clip(round(y), 0, h - 1))
    pad = max(1, int(np.ceil(radius_px)))
    x0, x1 = max(0, ix - pad), min(w, ix + pad + 1)
    y0, y1 = max(0, iy - pad), min(h, iy + pad + 1)
    patch = hot_pixel_mask[y0:y1, x0:x1]
    if not np.any(patch):
        return False
    if radius_px <= 1.5:
        return True
    pys, pxs = np.nonzero(patch)
    dists = np.hypot((pxs + x0) - x, (pys + y0) - y)
    return bool(np.any(dists <= radius_px))


def audit_stars(
    before: DetectedStars,
    after: DetectedStars,
    trail_mask: np.ndarray | None = None,
    hot_pixel_mask: np.ndarray | None = None,
    flat_norm_lum: np.ndarray | None = None,
    match_radius_px: float = 2.0,
    hot_pixel_max_npix: int = 2,
    hot_pixel_radius_px: float = 1.5,
) -> StarAuditResult:
    """
    Match before and after star lists within 2 px using cKDTree.

    Categories:
      - kept: matched within radius
      - removed: real extended source in before, missing in after
      - invented: in after, missing in before
      - brightness_changed: matched, but flux_after / flux_before < 0.5 or > 1.5
      - under_trail: inside trail mask dilated by 3 x FWHM — cannot verify
      - excused_hot_pixels: single-pixel spikes (raw_npix <= 2) fixed by hot-pixel step
    """
    trail_zone, dil_radius = build_trail_verification_mask(trail_mask, before)
    keep_b, trail_b_records, fragments_b = _split_trail_stars(before, trail_zone, raw_trail_mask=trail_mask)
    keep_a, _, _ = _split_trail_stars(after, trail_zone, raw_trail_mask=trail_mask)

    bx, by, bf = before.x[keep_b], before.y[keep_b], before.flux[keep_b]
    b_npix = before.raw_npix[keep_b]
    ax, ay, af = after.x[keep_a], after.y[keep_a], after.flux[keep_a]
    a_npix = after.raw_npix[keep_a]

    nb = len(bx)
    na = len(ax)

    matched_b = np.zeros(nb, dtype=bool)
    matched_a = np.zeros(na, dtype=bool)
    pairs: list[tuple[int, int]] = []

    if nb > 0 and na > 0:
        b_coords = np.column_stack([bx, by])
        a_coords = np.column_stack([ax, ay])
        tree_a = cKDTree(a_coords)
        candidates = tree_a.query_ball_point(b_coords, r=match_radius_px)
        all_edges: list[tuple[float, int, int]] = []
        for ib, nbrs in enumerate(candidates):
            for ia in nbrs:
                dist = float(np.hypot(bx[ib] - ax[ia], by[ib] - ay[ia]))
                all_edges.append((dist, ib, ia))
        all_edges.sort(key=lambda item: item[0])

        for _, ib, ia in all_edges:
            if not matched_b[ib] and not matched_a[ia]:
                matched_b[ib] = True
                matched_a[ia] = True
                pairs.append((ib, ia))

    kept_stars: list[StarRecord] = []
    changed_stars: list[StarRecord] = []
    removed_stars: list[StarRecord] = []
    invented_stars: list[StarRecord] = []
    excused_hp_stars: list[StarRecord] = []
    flux_pct_diffs: list[float] = []

    for ib, ia in pairs:
        fb = float(bf[ib])
        fa = float(af[ia])
        ratio = fa / max(fb, 1e-8)
        flux_pct_diffs.append(abs(fa - fb) / max(fb, 1e-8) * 100.0)
        is_changed = ratio < 0.5 or ratio > 1.5
        rec = StarRecord(
            x=float(ax[ia]),
            y=float(ay[ia]),
            flux_before=fb,
            flux_after=fa,
            flux_ratio=round(ratio, 3),
            npix=int(a_npix[ia]),
            status="brightness_changed" if is_changed else "kept",
        )
        kept_stars.append(rec)
        if is_changed:
            changed_stars.append(rec)

    for ib in np.flatnonzero(~matched_b):
        sx, sy = float(bx[ib]), float(by[ib])
        npix_val = int(b_npix[ib])
        if _is_excused_hot_pixel(
            sx,
            sy,
            npix_val,
            hot_pixel_mask,
            max_npix=hot_pixel_max_npix,
            radius_px=hot_pixel_radius_px,
        ):
            excused_hp_stars.append(
                StarRecord(
                    x=sx,
                    y=sy,
                    flux_before=float(bf[ib]),
                    flux_after=None,
                    flux_ratio=None,
                    npix=npix_val,
                    status="hot_pixel",
                )
            )
        else:
            removed_stars.append(
                StarRecord(
                    x=sx,
                    y=sy,
                    flux_before=float(bf[ib]),
                    flux_after=None,
                    flux_ratio=None,
                    npix=npix_val,
                    status="removed",
                )
            )

    for ia in np.flatnonzero(~matched_a):
        invented_stars.append(
            StarRecord(
                x=float(ax[ia]),
                y=float(ay[ia]),
                flux_before=None,
                flux_after=float(af[ia]),
                flux_ratio=None,
                npix=int(a_npix[ia]),
                status="invented",
            )
        )

    median_flux_change = float(np.median(flux_pct_diffs)) if flux_pct_diffs else 0.0

    flat_gt20_count = 0
    if flat_norm_lum is not None and changed_stars:
        fh, fw = flat_norm_lum.shape
        for star in changed_stars:
            fx = int(np.clip(round(star.x), 0, fw - 1))
            fy = int(np.clip(round(star.y), 0, fh - 1))
            if abs(float(flat_norm_lum[fy, fx]) - 1.0) > 0.20:
                flat_gt20_count += 1

    return StarAuditResult(
        before_total=nb - len(excused_hp_stars),
        after_total=na,
        under_trail_count=len(trail_b_records),
        excused_hot_pixels_count=len(excused_hp_stars),
        kept_count=len(kept_stars),
        removed_count=len(removed_stars),
        invented_count=len(invented_stars),
        brightness_changed_count=len(changed_stars),
        median_flux_change_pct=round(median_flux_change, 2),
        trail_dilation_px=dil_radius,
        brightness_changed_in_flat_gt20_count=flat_gt20_count,
        trail_fragments_excluded=fragments_b,
        kept_stars=kept_stars,
        removed_stars=removed_stars,
        invented_stars=invented_stars,
        changed_stars=changed_stars,
        under_trail_stars=trail_b_records,
        excused_hot_pixel_stars=excused_hp_stars,
    )
