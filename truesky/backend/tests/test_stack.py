"""
Synthetic end-to-end tests for TrueSky multi-frame calibration/alignment/stacking
and forced-photometry stacking audit.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import cv2
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from truesky.backend.pipeline.stack import stack_frames
from truesky.backend.pipeline.trails import remove_trails
from truesky.backend.truthcheck.stars import detect_stars
from truesky.backend.truthcheck.stack_audit import audit_stacked_stars, measure_forced_frame_support
from truesky.backend.tests.synthetic import _draw_line_mask


def _render_shifted_sky_frame(
    width: int,
    height: int,
    star_xy: np.ndarray,
    star_flux: np.ndarray,
    star_sigma: np.ndarray,
    dx: float,
    dy: float,
    angle_deg: float,
    rng: np.random.Generator,
    add_trail: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Render one shifted + rotated synthetic RGB sky frame with optional satellite trail."""
    cx, cy = width * 0.5, height * 0.5
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    canvas = np.full((height, width, 3), 0.04, dtype=np.float32)

    # Transform star positions cleanly onto this frame's shifted coordinate system
    sx = star_xy[:, 0] - cx
    sy = star_xy[:, 1] - cy
    tx = cx + dx + (sx * cos_a - sy * sin_a)
    ty = cy + dy + (sx * sin_a + sy * cos_a)

    for px, py, flux, sig in zip(tx, ty, star_flux, star_sigma):
        x0 = max(0, int(np.floor(px - 4.0 * sig)))
        x1 = min(width, int(np.ceil(px + 4.0 * sig)) + 1)
        y0 = max(0, int(np.floor(py - 4.0 * sig)))
        y1 = min(height, int(np.ceil(py + 4.0 * sig)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        gx = xx[y0:y1, x0:x1] - px
        gy = yy[y0:y1, x0:x1] - py
        r2 = gx * gx + gy * gy
        amp = flux / (2.0 * np.pi * sig * sig)
        psf = (amp * np.exp(-0.5 * r2 / (sig * sig))).astype(np.float32)
        canvas[y0:y1, x0:x1, :] += psf[:, :, None]

    # Add independent read + sky noise
    canvas += rng.normal(0.0, 0.008, size=canvas.shape).astype(np.float32)

    trail_mask = None
    if add_trail:
        trail_mask = _draw_line_mask(height, width, 80, 120, width - 80, height - 140, half_width=3.0)
        canvas[trail_mask, :] += 0.25

    return np.clip(canvas, 0.0, 1.0).astype(np.float32), trail_mask


def test_multi_frame_stacking_rejects_trail_and_invents_no_stars(tmp_path: Path) -> None:
    width, height = 800, 600
    rng_stars = np.random.default_rng(101)
    n_stars = 90
    xs = rng_stars.uniform(40.0, width - 40.0, size=n_stars)
    ys = rng_stars.uniform(40.0, height - 40.0, size=n_stars)
    # Keep stars well separated for unambiguous triangle matching & truth match
    star_xy = np.column_stack([xs, ys]).astype(np.float32)
    star_flux = rng_stars.uniform(1.8, 5.5, size=n_stars).astype(np.float32)
    star_sigma = rng_stars.uniform(1.3, 1.8, size=n_stars).astype(np.float32)

    lights_dir = tmp_path / "lights"
    lights_dir.mkdir()

    shifts = [
        (0.0, 0.0, 0.0),
        (5.5, -3.0, 0.1),
        (-4.0, 6.2, -0.15),
        (8.0, 4.5, 0.2),   # Frame 3 will carry the satellite trail
        (-6.5, -5.0, -0.1),
        (3.2, 7.1, 0.05),
        (-7.0, 2.4, 0.12),
        (4.8, -6.4, -0.08),
        (-2.5, -3.5, 0.18),
        (6.0, 1.5, -0.12),
    ]

    trail_frame_mask = None
    for i, (dx, dy, ang) in enumerate(shifts):
        has_trail = i == 3
        frame_rng = np.random.default_rng(1000 + i)
        img, tmask = _render_shifted_sky_frame(
            width,
            height,
            star_xy,
            star_flux,
            star_sigma,
            dx,
            dy,
            ang,
            frame_rng,
            add_trail=has_trail,
        )
        if has_trail:
            trail_frame_mask = tmask
        fits_cube = np.transpose(img, (2, 0, 1)).astype(np.float32)
        fits.writeto(lights_dir / f"light_{i:02d}.fits", fits_cube, overwrite=True)

    with tempfile.TemporaryDirectory() as tmpd:
        aligned_cube = np.memmap(
            Path(tmpd) / "cube.dat",
            dtype=np.float32,
            mode="w+",
            shape=(len(shifts), height, width, 3),
        )
        res = stack_frames(
            input_dir=lights_dir,
            calibration_dir=None,
            kappa=3.5,
            max_iters=3,
            tile_size=128,
            min_coverage_frac=0.80,
            output_fits_path=tmp_path / "stacked.fits",
            rejection_map_npy_path=tmp_path / "rejection.npy",
            aligned_cube_out=aligned_cube,
        )

        assert res.frames_used == 10
        assert res.frames_skipped == 0
        assert res.peak_ram_mb < 4096.0
        assert res.noise_sigma_stack < res.noise_sigma_single * 0.45
        assert res.crop_box is not None
        cy0, cy1, cx0, cx1 = res.crop_box
        assert res.stacked_image.shape == (cy1 - cy0, cx1 - cx0, 3)
        assert (tmp_path / "stacked.fits").exists()
        assert (tmp_path / "rejection.npy").exists()

        # Trail pixels must be rejected in the rejection map & absent from final stack
        assert res.total_rejected_pixels > 500
        trails_left = remove_trails(res.stacked_image)
        assert trails_left.count == 0

        # Stacking audit on cropped stack & cropped aligned frames
        cropped_cube = aligned_cube[: res.frames_used, cy0:cy1, cx0:cx1, :]
        audit = audit_stacked_stars(
            stacked_image=res.stacked_image,
            aligned_cube=cropped_cube,
            n_aligned=res.frames_used,
            ref_star_count=res.reference_star_count,
        )
        assert audit.stack_star_count >= int(0.85 * n_stars)
        assert audit.confirmed_count == audit.stack_star_count
        assert audit.flagged_count == 0

        # Verify zero invented stars relative to shifted & cropped true star coordinates
        ref_idx_num = int(res.reference_filename.split("_")[1].split(".")[0])
        rdx, rdy, rang = shifts[ref_idx_num]
        rrad = np.deg2rad(rang)
        rcos, rsin = float(np.cos(rrad)), float(np.sin(rrad))
        sx = star_xy[:, 0] - width * 0.5
        sy = star_xy[:, 1] - height * 0.5
        ref_truth_xy = np.column_stack([
            width * 0.5 + rdx + (sx * rcos - sy * rsin) - cx0,
            height * 0.5 + rdy + (sx * rsin + sy * rcos) - cy0,
        ])

        stack_det = detect_stars(res.stacked_image)
        det_xy = np.column_stack([stack_det.x, stack_det.y])
        dists_to_truth, _ = cKDTree(ref_truth_xy).query(det_xy, k=1)
        invented = int(np.count_nonzero(dists_to_truth > 2.5))
        assert invented == 0

        # Negative control on random empty-sky spots (>= 15 px from stars): false positives < 5%
        crop_h, crop_w = res.stacked_image.shape[:2]
        star_tree = cKDTree(det_xy)
        rng_neg = np.random.default_rng(77)
        neg_pts = []
        while len(neg_pts) < len(det_xy):
            rx = float(rng_neg.uniform(20.0, crop_w - 20.0))
            ry = float(rng_neg.uniform(20.0, crop_h - 20.0))
            d, _ = star_tree.query([rx, ry], k=1)
            if d >= 15.0:
                neg_pts.append((rx, ry))
        neg_arr = np.array(neg_pts, dtype=np.float64)
        neg_passed, _ = measure_forced_frame_support(
            xs=neg_arr[:, 0],
            ys=neg_arr[:, 1],
            aligned_cube=cropped_cube,
            n_aligned=res.frames_used,
        )
        assert neg_passed < max(2, int(0.05 * len(neg_pts)))
