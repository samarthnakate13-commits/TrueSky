"""
Hot pixel detector and remover for TrueSky.

Detects isolated single-pixel sensor defects that are much brighter than their
3x3 and 5x5 neighborhood medians while their 4 immediate neighbors stay near the
sky background, skipping any pixel within 2 px of a real extended source
(sep 3-sigma, npix >= 3 without matched filtering), and replaces only those
isolated pixels with the 3x3 median.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
import sep

from .loader import to_luminance


@dataclass
class HotPixelResult:
    """Output of the hot pixel removal step."""

    image: np.ndarray       # Cleaned float32 image, same shape as input
    mask: np.ndarray        # 2D boolean mask (H, W) of fixed hot pixels
    count: int              # Number of hot pixels fixed
    dark_hot_count: int = 0 # Master_Dark >5-sigma pixels included pre-debayer


def _build_extended_source_exclusion(img: np.ndarray) -> np.ndarray:
    """
    Identify real sources (npix >= 3 at 3 sigma in the unfiltered image) and
    dilate by 2 px so hot-pixel removal never clips compact star or galaxy cores.
    """
    lum = np.ascontiguousarray(to_luminance(img), dtype=np.float32)
    h, w = lum.shape
    bw = max(32, min(128, w // 12))
    bh = max(32, min(128, h // 12))
    bkg = sep.Background(lum, bw=bw, bh=bh, fw=3, fh=3)
    data_sub = np.ascontiguousarray(lum - bkg.back(), dtype=np.float32)
    rms = float(bkg.globalrms)
    if rms <= 1e-7:
        med = float(np.median(data_sub))
        rms = float(1.4826 * np.median(np.abs(data_sub - med)))
    rms = max(rms, 1e-6)

    # Connected components of unfiltered pixels > 3 sigma; keep only real sources with npix >= 3
    above = (data_sub > (3.0 * rms)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(above, connectivity=8)
    keep_label = stats[:, cv2.CC_STAT_AREA] >= 3
    keep_label[0] = False
    src_mask = keep_label[labels].astype(np.uint8) * 255

    # Skip any pixel within 2 px of an extended 3-sigma source
    dilated = cv2.dilate(src_mask, np.ones((5, 5), dtype=np.uint8))
    return dilated > 0


def _detect_and_fix_channel(
    channel: np.ndarray,
    source_exclusion: np.ndarray,
    sigma_thresh: float = 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect and replace isolated hot pixels in a single 2D float32 channel."""
    ch = channel.astype(np.float32, copy=False)
    med3 = cv2.medianBlur(ch, 3)
    med5 = cv2.medianBlur(ch, 5)

    # Local noise estimate around the 3x3 median
    abs_dev = np.abs(ch - med3)
    global_mad = float(1.4826 * np.median(abs_dev))
    local_mad = 1.2533 * cv2.blur(abs_dev, (15, 15))
    local_sigma = np.maximum(local_mad, max(global_mad, 1e-6))

    excess = ch - med3
    bright_center = excess > (sigma_thresh * local_sigma)

    # Check 4-connected neighbors against both 3x3 and 5x5 local medians
    padded = np.pad(ch, 1, mode="edge")
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]

    max_neighbor = np.maximum(np.maximum(up, down), np.maximum(left, right))
    neighbor_excess_3 = max_neighbor - med3
    neighbor_excess_5 = max_neighbor - med5

    sky_tol = 4.0 * max(global_mad, 1e-6)
    isolated = (
        (neighbor_excess_3 <= sky_tol)
        & (neighbor_excess_5 <= sky_tol)
        & (neighbor_excess_3 < 0.12 * np.maximum(excess, 1e-8))
    )
    mask = bright_center & isolated & (~source_exclusion)

    # Exclude 1-pixel border to avoid boundary artifacts
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    cleaned = ch.copy()
    cleaned[mask] = med3[mask]
    return cleaned, mask


def build_dark_hot_pixel_mask(dark_2d: np.ndarray, sigma_thresh: float = 5.0) -> np.ndarray:
    """
    Build a hot-pixel boolean map from Master_Dark by flagging pixels
    > sigma_thresh * sigma above median within each 2x2 Bayer sub-channel.
    """
    dark = dark_2d.astype(np.float32, copy=False)
    mask = np.zeros(dark.shape[:2], dtype=bool)
    for r in (0, 1):
        for c in (0, 1):
            sub = dark[r::2, c::2]
            med = float(np.median(sub))
            sigma = max(float(1.4826 * np.median(np.abs(sub - med))), 1e-6)
            mask[r::2, c::2] = sub > (med + float(sigma_thresh) * sigma)
    return mask


def remove_hot_pixels_bayer(
    raw_bayer: np.ndarray,
    dark_hot_mask: np.ndarray | None = None,
    sigma_thresh: float = 8.0,
) -> HotPixelResult:
    """
    Detect and replace isolated hot pixels on raw 2D Bayer data BEFORE debayering,
    operating inside each same-colour sub-channel so debayering cannot smear them
    into 3x3 blobs. Replaces flagged pixels (plus any dark_hot_mask pixels) with
    the 3x3 median of same-colour neighbours.
    """
    if raw_bayer.ndim != 2:
        raise ValueError(f"Expected 2D raw Bayer mosaic, got shape {raw_bayer.shape}")

    cleaned = raw_bayer.astype(np.float32, copy=True)
    light_mask = np.zeros(raw_bayer.shape, dtype=bool)
    dark_count = int(np.count_nonzero(dark_hot_mask)) if dark_hot_mask is not None else 0

    for r in (0, 1):
        for c in (0, 1):
            sub = raw_bayer[r::2, c::2].astype(np.float32, copy=False)
            excl = _build_extended_source_exclusion(sub)
            sub_clean, sub_light_mask = _detect_and_fix_channel(
                sub, excl, sigma_thresh=sigma_thresh
            )
            if dark_hot_mask is not None:
                dark_sub = dark_hot_mask[r::2, c::2]
                if np.any(dark_sub):
                    med3_sub = cv2.medianBlur(sub, 3)
                    sub_clean[dark_sub] = med3_sub[dark_sub]
            cleaned[r::2, c::2] = sub_clean
            light_mask[r::2, c::2] = sub_light_mask

    return HotPixelResult(
        image=cleaned,
        mask=light_mask,
        count=int(np.count_nonzero(light_mask)),
        dark_hot_count=dark_count,
    )


def remove_hot_pixels(img: np.ndarray, sigma_thresh: float = 9.0) -> HotPixelResult:
    """
    Detect and replace hot pixels in a linear float32 image (2D or 3-channel RGB).

    Returns the cleaned image, a 2D boolean mask of fixed pixels, and the count.
    """
    source_exclusion = _build_extended_source_exclusion(img)

    if img.ndim == 2:
        cleaned, mask = _detect_and_fix_channel(img, source_exclusion, sigma_thresh=sigma_thresh)
        return HotPixelResult(image=cleaned, mask=mask, count=int(np.count_nonzero(mask)))

    if img.ndim == 3 and img.shape[2] == 3:
        cleaned_channels = []
        combined_mask = np.zeros(img.shape[:2], dtype=bool)
        for c in range(3):
            ch_clean, ch_mask = _detect_and_fix_channel(
                img[:, :, c], source_exclusion, sigma_thresh=sigma_thresh
            )
            cleaned_channels.append(ch_clean)
            combined_mask |= ch_mask
        cleaned = np.stack(cleaned_channels, axis=2).astype(np.float32)
        return HotPixelResult(
            image=cleaned,
            mask=combined_mask,
            count=int(np.count_nonzero(combined_mask)),
        )

    raise ValueError(f"Expected 2D or 3-channel image, got shape {img.shape}")
