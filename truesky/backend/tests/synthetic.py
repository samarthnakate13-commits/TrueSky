"""
Synthetic night-sky generator for deterministic testing of TrueSky.

Builds a 2000x1500 RGB sky image with 300 known Gaussian stars (fixed seed),
a linear light-pollution gradient plus radial vignetting, Gaussian + Poisson
noise, 2 straight satellite trails, and 50 isolated hot pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from astropy.io import fits


@dataclass
class SyntheticSkyTruth:
    """Ground-truth metadata for the generated synthetic night-sky image."""

    image: np.ndarray               # Linear float32 RGB image (H, W, 3) in [0, 1]
    star_xy: np.ndarray             # Shape (300, 2) [x, y]
    star_flux: np.ndarray           # Shape (300,) total integrated luminance flux
    star_sigma: np.ndarray          # Shape (300,) Gaussian sigma in pixels
    trail_endpoints: list[tuple[int, int, int, int]]
    trail_mask: np.ndarray          # True 2D boolean mask of synthetic trails
    hot_pixel_xy: np.ndarray        # Shape (50, 2) [x, y]
    hot_pixel_mask: np.ndarray      # True 2D boolean mask of synthetic hot pixels


def _draw_line_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int, half_width: float = 3.5) -> np.ndarray:
    """Build an exact boolean mask around a line segment."""
    yy, xx = np.mgrid[0:h, 0:w]
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    denom = dx * dx + dy * dy
    t = np.clip(((xx - x1) * dx + (yy - y1) * dy) / denom, 0.0, 1.0)
    px = x1 + t * dx
    py = y1 + t * dy
    dist2 = (xx - px) ** 2 + (yy - py) ** 2
    return dist2 <= (half_width ** 2)


def generate_synthetic_sky(
    width: int = 2000,
    height: int = 1500,
    n_stars: int = 300,
    n_hot_pixels: int = 50,
    seed: int = 42,
) -> SyntheticSkyTruth:
    """Generate a deterministic synthetic astrophotography image with ground truth."""
    rng = np.random.default_rng(seed)

    # 1. Background: linear light-pollution gradient + radial vignetting
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / float(width - 1)
    yn = yy / float(height - 1)

    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    r2 = ((xx - cx) / (width * 0.5)) ** 2 + ((yy - cy) / (height * 0.5)) ** 2
    vignetting = 1.0 - 0.16 * np.clip(r2, 0.0, 2.0)

    # Left/bottom-left warm city light pollution glow
    linear_glow = 0.045 + 0.15 * (1.0 - xn) + 0.06 * yn
    bg_r = (linear_glow * 1.12) * vignetting
    bg_g = (linear_glow * 0.98) * vignetting
    bg_b = (linear_glow * 0.84) * vignetting
    canvas = np.stack([bg_r, bg_g, bg_b], axis=2).astype(np.float32)

    # 2. Define 2 straight satellite trails first so we know exact trail locations
    trails = [
        (140, 210, 1840, 960),
        (360, 1360, 1680, 170),
    ]
    trail_mask = np.zeros((height, width), dtype=bool)
    trail_signal = np.zeros((height, width), dtype=np.float32)

    for idx, (x1, y1, x2, y2) in enumerate(trails):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        denom = dx * dx + dy * dy
        t = np.clip(((xx - x1) * dx + (yy - y1) * dy) / denom, 0.0, 1.0)
        dist2 = (xx - (x1 + t * dx)) ** 2 + (yy - (y1 + t * dy)) ** 2
        amp = 0.18 if idx == 0 else 0.14
        sigma_t = 1.6
        prof = amp * np.exp(-0.5 * dist2 / (sigma_t ** 2))
        trail_signal += prof
        trail_mask |= dist2 <= (3.5 ** 2)

    # 3. Generate 300 Gaussian stars (well separated & away from edges/trails)
    stars_xy = []
    stars_flux = []
    stars_sigma = []
    margin = 30
    attempts = 0
    while len(stars_xy) < n_stars and attempts < 50000:
        attempts += 1
        sx = float(rng.uniform(margin, width - margin))
        sy = float(rng.uniform(margin, height - margin))
        ix, iy = int(round(sx)), int(round(sy))
        if trail_mask[iy, ix]:
            continue
        # Ensure clean separation (> 14 px) so synthetic stars don't self-merge
        if stars_xy:
            prev = np.asarray(stars_xy, dtype=np.float32)
            d2 = np.min((prev[:, 0] - sx) ** 2 + (prev[:, 1] - sy) ** 2)
            if d2 < 14.0 ** 2:
                continue

        sig = float(rng.uniform(1.6, 2.5))
        peak = float(rng.uniform(0.08, 0.65))
        total_flux = float(2.0 * math.pi * (sig ** 2) * peak)

        # Realistic subtle star color temperature variation (blue-white to warm gold)
        tint = rng.uniform(-0.12, 0.12)
        color_mult = np.array([1.0 + tint, 1.0, 1.0 - tint], dtype=np.float32)

        r_box = int(math.ceil(4.5 * sig))
        x0, x1_b = max(0, ix - r_box), min(width, ix + r_box + 1)
        y0, y1_b = max(0, iy - r_box), min(height, iy + r_box + 1)
        patch_x = xx[y0:y1_b, x0:x1_b] - sx
        patch_y = yy[y0:y1_b, x0:x1_b] - sy
        gauss = peak * np.exp(-0.5 * (patch_x ** 2 + patch_y ** 2) / (sig ** 2))
        canvas[y0:y1_b, x0:x1_b] += gauss[:, :, None] * color_mult[None, None, :]

        stars_xy.append((sx, sy))
        stars_flux.append(total_flux)
        stars_sigma.append(sig)

    # Add satellite trails to all 3 channels (neutral white-grey satellite reflection)
    canvas += trail_signal[:, :, None]

    # 4. Add Poisson shot noise + Gaussian sensor read noise
    adu_gain = 15000.0
    poisson_noisy = rng.poisson(np.clip(canvas, 0.0, 1.0) * adu_gain).astype(np.float32) / adu_gain
    read_noise = rng.normal(0.0, 0.004, size=canvas.shape).astype(np.float32)
    canvas = np.clip(poisson_noisy + read_noise, 0.0, 1.0).astype(np.float32)

    # 5. Add 50 isolated hot pixels away from stars and trails
    star_arr = np.asarray(stars_xy, dtype=np.float32)
    hp_coords = []
    hp_mask = np.zeros((height, width), dtype=bool)
    while len(hp_coords) < n_hot_pixels:
        hx = int(rng.integers(5, width - 5))
        hy = int(rng.integers(5, height - 5))
        if hp_mask[hy, hx] or trail_mask[hy, hx]:
            continue
        # Stay at least 2 px away from other hot pixels so 4-neighbors stay clean
        if np.any(hp_mask[hy - 2 : hy + 3, hx - 2 : hx + 3]):
            continue
        d2 = np.min((star_arr[:, 0] - hx) ** 2 + (star_arr[:, 1] - hy) ** 2)
        if d2 < 10.0 ** 2:
            continue
        spike = float(rng.uniform(0.45, 0.85))
        # Randomly make some single-channel and some white hot pixels
        mode = int(rng.integers(0, 4))
        if mode == 3:
            canvas[hy, hx, :] = np.clip(canvas[hy, hx, :] + spike, 0.0, 1.0)
        else:
            canvas[hy, hx, mode] = np.clip(canvas[hy, hx, mode] + spike, 0.0, 1.0)
        hp_mask[hy, hx] = True
        hp_coords.append((hx, hy))

    return SyntheticSkyTruth(
        image=canvas,
        star_xy=star_arr,
        star_flux=np.asarray(stars_flux, dtype=np.float32),
        star_sigma=np.asarray(stars_sigma, dtype=np.float32),
        trail_endpoints=trails,
        trail_mask=trail_mask,
        hot_pixel_xy=np.asarray(hp_coords, dtype=np.int32),
        hot_pixel_mask=hp_mask,
    )


def save_synthetic_fits(output_path: str | Path, seed: int = 42) -> tuple[Path, SyntheticSkyTruth]:
    """Generate the synthetic sky and write it as a FITS file."""
    truth = generate_synthetic_sky(seed=seed)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # FITS convention stores color cubes as (C, H, W)
    fits_data = np.transpose(truth.image, (2, 0, 1)).astype(np.float32)
    fits.writeto(out, fits_data, overwrite=True)
    return out, truth
