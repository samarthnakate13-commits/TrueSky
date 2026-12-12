"""
Display-only stretch utilities for TrueSky.

Computes one deterministic stretch scale and softening from the original image,
and anchors each displayed image's black point to its own sky median - 2 sigma
so background sky appears at the exact same neutral grey in both Before and
After views. Linear data for all Truth Check calculations is never touched.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .loader import to_luminance


@dataclass
class StretchParams:
    """Fixed display-stretch scale and softening computed from the original linear image."""

    scale_range: float
    asinh_softening: float


def compute_stretch_params(original_linear: np.ndarray, calibration_offset: float = 0.0) -> StretchParams:
    """
    Compute fair display-stretch scale and softening from the original image's sky stats.
    """
    lum = to_luminance(original_linear)
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med)))
    sigma = max(1.4826 * mad, 1e-4)

    bp = max(0.0, med - 2.0 * sigma)
    p999 = float(np.percentile(lum, 99.9))
    whitepoint = max(bp + 10.0 * sigma, p999, bp + 0.20)
    scale_range = max(whitepoint - bp, 1e-4)
    softening = max(8.0 * sigma, 0.015)

    return StretchParams(
        scale_range=scale_range,
        asinh_softening=softening,
    )


def apply_display_stretch(
    img_linear: np.ndarray,
    params: StretchParams,
    is_calibrated_after: bool = False,
) -> np.ndarray:
    """
    Apply deterministic asinh display stretch using the shared scale/softening,
    anchoring this image's black point to its own sky median - 2 sigma.
    """
    arr = img_linear.astype(np.float32, copy=False)
    lum = to_luminance(arr)
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med)))
    sigma = max(1.4826 * mad, 1e-4)
    bp = max(0.0, med - 2.0 * sigma)

    normed = np.clip((arr - bp) / params.scale_range, 0.0, 1.0)
    a = max(params.asinh_softening / params.scale_range, 1e-3)
    stretched = np.arcsinh(normed / a) / np.arcsinh(1.0 / a)
    return np.clip(stretched, 0.0, 1.0).astype(np.float32)


def to_uint8_rgb(img_01: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] float32 grayscale or RGB image to uint8 RGB for PNG saving."""
    u8 = np.clip(np.round(img_01 * 255.0), 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        return np.stack([u8, u8, u8], axis=2)
    return u8[:, :, :3]
