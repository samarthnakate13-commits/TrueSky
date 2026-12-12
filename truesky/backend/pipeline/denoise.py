"""
Star-safe noise reduction for TrueSky.

Applies mild Non-Local Means denoising to smooth background sky grain while
building a soft-edged star protection mask from sep detections so star cores
and wings remain completely untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
import sep
from skimage.restoration import denoise_nl_means

from .loader import to_luminance


@dataclass
class DenoiseResult:
    """Output of the star-safe denoising step."""

    image: np.ndarray           # Denoised float32 image [0, 1]
    star_mask: np.ndarray       # Soft float32 protection mask [0, 1] (1 = star protected)
    sigma_before: float         # Estimated background noise sigma before denoising
    sigma_after: float          # Estimated background noise sigma after denoising
    noise_reduction_pct: float  # Percentage reduction in background noise sigma


def _build_soft_star_mask(lum: np.ndarray) -> tuple[np.ndarray, float]:
    """Build a soft float32 mask in [0, 1] protecting detected stars (ellipse x 2.5 radius)."""
    arr = np.ascontiguousarray(lum, dtype=np.float32)
    h, w = arr.shape
    bw = max(32, min(128, w // 12))
    bh = max(32, min(128, h // 12))
    bkg = sep.Background(arr, bw=bw, bh=bh, fw=3, fh=3)
    data_sub = arr - bkg.back()
    rms = float(bkg.globalrms)
    if rms <= 1e-7:
        rms = float(1.4826 * np.median(np.abs(data_sub - np.median(data_sub))))
    rms = max(rms, 1e-6)

    sep.set_extract_pixstack(max(300000, h * w // 4))
    objects = sep.extract(data_sub, thresh=2.5, err=rms, minarea=3)

    hard_mask = np.zeros((h, w), dtype=np.float32)
    for obj in objects:
        cx = int(round(float(obj["x"])))
        cy = int(round(float(obj["y"])))
        ax1 = max(4, int(round(float(obj["a"]) * 2.5)))
        ax2 = max(4, int(round(float(obj["b"]) * 2.5)))
        angle_deg = float(np.degrees(obj["theta"]))
        cv2.ellipse(hard_mask, (cx, cy), (ax1, ax2), angle_deg, 0, 360, 1.0, -1)

    # Feather outward only so the star core stays 100% protected without hard rings
    feathered = cv2.GaussianBlur(hard_mask, (0, 0), sigmaX=2.0)
    soft_mask = np.clip(np.maximum(hard_mask, feathered), 0.0, 1.0).astype(np.float32)
    return soft_mask, rms


def _estimate_bg_sigma(lum: np.ndarray, protect_mask: np.ndarray) -> float:
    """Estimate background pixel noise sigma via MAD outside star/trail masks."""
    bg_pixels = lum[protect_mask < 0.05]
    if bg_pixels.size < 100:
        bg_pixels = lum.ravel()
    med = float(np.median(bg_pixels))
    mad = float(np.median(np.abs(bg_pixels - med)))
    return max(1.4826 * mad, 1e-7)


def denoise_image(
    img: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    strength: float = 0.35,
) -> DenoiseResult:
    """
    Mildly denoise sky background using Non-Local Means while protecting all stars.

    Inside star masks (and any exclude_mask), original un-denoised pixels are kept
    via soft blending so stars are never blurred or ringed.
    """
    lum_before = to_luminance(img)
    star_mask, _ = _build_soft_star_mask(lum_before)
    protect_mask = star_mask.copy()
    if exclude_mask is not None:
        protect_mask = np.maximum(protect_mask, exclude_mask.astype(np.float32))

    sigma_before = _estimate_bg_sigma(lum_before, protect_mask)

    # Low-strength NLM filtering in native float32 precision
    h_param = max(1e-5, strength * sigma_before)
    is_color = img.ndim == 3 and img.shape[2] == 3

    denoised_full = denoise_nl_means(
        img.astype(np.float32),
        h=h_param,
        sigma=sigma_before,
        patch_size=5,
        patch_distance=6,
        fast_mode=True,
        channel_axis=-1 if is_color else None,
        preserve_range=True,
    ).astype(np.float32)

    if is_color:
        alpha = star_mask[:, :, None]
    else:
        alpha = star_mask

    blended = alpha * img.astype(np.float32) + (1.0 - alpha) * denoised_full
    blended = np.clip(blended, 0.0, 1.0).astype(np.float32)

    lum_after = to_luminance(blended)
    sigma_after = _estimate_bg_sigma(lum_after, protect_mask)
    reduction_pct = max(0.0, (sigma_before - sigma_after) / max(sigma_before, 1e-7) * 100.0)

    return DenoiseResult(
        image=blended,
        star_mask=star_mask,
        sigma_before=sigma_before,
        sigma_after=sigma_after,
        noise_reduction_pct=round(reduction_pct, 1),
    )
