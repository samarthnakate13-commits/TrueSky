"""
Change-map and star-audit overlay renderers for TrueSky.

Change map draws on a GREYSCALE stretched 'after' image:
  - Blue: low-alpha heat (0-40%) scaled to the background model above pedestal
  - Green: only where |denoise change| > 1 sigma of background
  - Yellow: satellite trail filled (not real data)
  - Magenta: hot pixels drawn as 6 px circles

Star audit draws on the color stretched 'after' image:
  - Kept: green circle, Brightness changed: orange circle,
    Removed: red circle, Invented: red X + orange circle.
"""

from __future__ import annotations

import cv2
import numpy as np

from .audit import StarAuditResult


def render_change_map(
    after_stretched_u8: np.ndarray,
    bg_model_lum: np.ndarray,
    pedestal: float,
    trail_mask: np.ndarray,
    hot_pixel_mask: np.ndarray,
    denoise_delta_lum: np.ndarray,
    bg_sigma: float = 0.0,
) -> np.ndarray:
    """
    Blend color-coded cleaning masks onto a GREYSCALE stretched 'after' image.
    """
    gray_u8 = cv2.cvtColor(after_stretched_u8, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray_u8, gray_u8, gray_u8], axis=2).astype(np.float32) / 255.0

    # Blue: absolute opacity scaled by 5 * background sigma (no normalizing a flat sky to 40%)
    bg_floor = float(np.percentile(bg_model_lum, 5))
    glow_removed = np.maximum(bg_model_lum.astype(np.float32) - bg_floor, 0.0)
    if bg_sigma > 1e-6:
        bg_strength = np.clip(glow_removed / (5.0 * float(bg_sigma)), 0.0, 0.40)
    else:
        bg_max = float(np.max(glow_removed))
        bg_strength = np.clip(glow_removed / bg_max, 0.0, 1.0) * 0.40 if bg_max > 1e-6 else np.zeros_like(glow_removed)

    out = base.copy()
    blue = np.array([64.0 / 255.0, 140.0 / 255.0, 1.0], dtype=np.float32)
    out = out * (1.0 - bg_strength[:, :, None]) + blue[None, None, :] * bg_strength[:, :, None]

    # Green: only where |denoise change| > 1 sigma of background
    dn_abs = np.abs(denoise_delta_lum.astype(np.float32))
    thresh = max(float(bg_sigma), 1e-6)
    dn_over = np.where(dn_abs > thresh, dn_abs - thresh, 0.0)
    if np.any(dn_over > 0):
        dn_scale = max(float(np.percentile(dn_over[dn_over > 0], 98.0)), 1e-6)
        dn_strength = np.where(dn_abs > thresh, np.clip(0.25 + 0.35 * (dn_over / dn_scale), 0.0, 0.60), 0.0)
        green = np.array([60.0 / 255.0, 215.0 / 255.0, 130.0 / 255.0], dtype=np.float32)
        out = out * (1.0 - dn_strength[:, :, None]) + green[None, None, :] * dn_strength[:, :, None]

    # Yellow: satellite trail filled
    if np.any(trail_mask):
        yellow = np.array([250.0 / 255.0, 210.0 / 255.0, 40.0 / 255.0], dtype=np.float32)
        alpha_t = (trail_mask.astype(np.float32) * 0.65)[:, :, None]
        out = out * (1.0 - alpha_t) + yellow[None, None, :] * alpha_t

    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

    # Magenta: hot pixels drawn as 6 px circles
    if np.any(hot_pixel_mask):
        hp_yx = np.argwhere(hot_pixel_mask)
        for y, x in hp_yx:
            cv2.circle(out_u8, (int(x), int(y)), 6, (240, 60, 220), 2, lineType=cv2.LINE_AA)

    return out_u8


def render_star_audit_overlay(
    after_stretched_u8: np.ndarray,
    audit: StarAuditResult,
) -> np.ndarray:
    """
    Draw star-audit markers onto the stretched 'after' image:
      - Kept: green circle
      - Brightness changed: orange circle
      - Removed: red circle
      - Invented: red X + orange circle
    """
    canvas = after_stretched_u8.copy()
    h, w = canvas.shape[:2]
    radius = max(7, min(14, int(round(min(h, w) / 140.0))))
    thickness = 1 if min(h, w) < 1200 else 2

    green = (34, 197, 94)
    orange = (245, 158, 11)
    red = (239, 68, 68)

    for star in audit.kept_stars:
        cx, cy = int(round(star.x)), int(round(star.y))
        color = orange if star.status == "brightness_changed" else green
        cv2.circle(canvas, (cx, cy), radius, color, thickness, lineType=cv2.LINE_AA)

    for star in audit.removed_stars:
        cx, cy = int(round(star.x)), int(round(star.y))
        cv2.circle(canvas, (cx, cy), radius + 2, red, thickness, lineType=cv2.LINE_AA)

    for star in audit.invented_stars:
        cx, cy = int(round(star.x)), int(round(star.y))
        cv2.circle(canvas, (cx, cy), radius + 2, orange, thickness, lineType=cv2.LINE_AA)
        arm = max(5, radius - 2)
        cv2.line(canvas, (cx - arm, cy - arm), (cx + arm, cy + arm), red, thickness + 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (cx - arm, cy + arm), (cx + arm, cy - arm), red, thickness + 1, lineType=cv2.LINE_AA)

    return canvas
