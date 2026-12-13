"""
Two-stage Truth Check orchestrator for TrueSky.

Stage 1 (Calibration Audit, when calibration applied):
  Compares raw debayered original -> calibrated_rgb using identical sep detection
  and background subtraction settings to measure calibration fidelity.

Stage 2 (Truth Check):
  Uses calibrated_rgb (or raw original if calibration was skipped) as the single
  pre-cleaning baseline for star detection, star audit, residual analysis, Truth
  Score, and change-map / star-audit overlays. Raw original stays untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from truesky.backend.pipeline.loader import to_luminance
from truesky.backend.pipeline.runner import CleaningPipelineResult
from .stars import DetectedStars, detect_stars
from .audit import StarAuditResult, audit_stars
from .residual import ResidualResult, analyze_residual
from .changemap import render_change_map, render_star_audit_overlay
from .score import TruthScoreResult, compute_truth_score


@dataclass
class TruthCheckResult:
    """All outputs of Stage 1 Calibration Audit and Stage 2 Truth Check."""

    before_stars: DetectedStars
    after_stars: DetectedStars
    audit: StarAuditResult
    residual: ResidualResult
    score: TruthScoreResult
    changemap_u8: np.ndarray
    staraudit_u8: np.ndarray
    calibration_audit: StarAuditResult | None = None


def run_truth_check(cleaning: CleaningPipelineResult) -> TruthCheckResult:
    """
    Execute Stage 1 Calibration Audit (if calibrated) and Stage 2 Truth Check.
    """
    cal = cleaning.calibration
    cal_audit: StarAuditResult | None = None

    if cal.applied and cal.calibrated_rgb is not None:
        raw_stars = detect_stars(cleaning.working_original)
        cal_stars = detect_stars(
            cal.calibrated_rgb,
            rms_override=raw_stars.global_rms,
        )
        stage1_hp_mask: np.ndarray | None = None
        if cal.bayer_hot_pixels_mask is not None and cal.dark_hot_pixels_mask is not None:
            stage1_hp_mask = cal.bayer_hot_pixels_mask | cal.dark_hot_pixels_mask
        elif cal.bayer_hot_pixels_mask is not None:
            stage1_hp_mask = cal.bayer_hot_pixels_mask
        elif cal.dark_hot_pixels_mask is not None:
            stage1_hp_mask = cal.dark_hot_pixels_mask

        cal_audit = audit_stars(
            before=raw_stars,
            after=cal_stars,
            hot_pixel_mask=stage1_hp_mask,
            hot_pixel_max_npix=12,
            hot_pixel_radius_px=2.0,
            flat_norm_lum=cal.flat_norm_lum,
            match_radius_px=2.0,
        )
        pre_cleaning = cal.calibrated_rgb
    else:
        pre_cleaning = cleaning.working_original

    before_stars = detect_stars(pre_cleaning)
    after_stars = detect_stars(
        cleaning.denoise.image,
        rms_override=before_stars.global_rms,
    )

    audit = audit_stars(
        before=before_stars,
        after=after_stars,
        trail_mask=cleaning.trails.mask,
        hot_pixel_mask=cleaning.hot_pixels.mask,
        flat_norm_lum=cal.flat_norm_lum,
        match_radius_px=2.0,
    )

    residual = analyze_residual(
        original_linear=pre_cleaning,
        after_linear=cleaning.denoise.image,
        bg_model_lum=cleaning.background.model_lum,
        pedestal=cleaning.background.pedestal,
        before_rms=before_stars.global_rms,
        trail_mask=cleaning.trails.mask,
        hot_pixel_mask=cleaning.hot_pixels.mask,
    )

    score = compute_truth_score(audit, residual)

    denoise_delta = to_luminance(cleaning.background.image) - to_luminance(cleaning.denoise.image)
    changemap_u8 = render_change_map(
        after_stretched_u8=cleaning.after_stretched,
        bg_model_lum=cleaning.background.model_lum,
        pedestal=cleaning.background.pedestal,
        trail_mask=cleaning.trails.mask,
        hot_pixel_mask=cleaning.hot_pixels.mask,
        denoise_delta_lum=denoise_delta,
        bg_sigma=cleaning.denoise.sigma_before,
    )
    staraudit_u8 = render_star_audit_overlay(
        after_stretched_u8=cleaning.after_stretched,
        audit=audit,
    )

    return TruthCheckResult(
        before_stars=before_stars,
        after_stars=after_stars,
        audit=audit,
        residual=residual,
        score=score,
        changemap_u8=changemap_u8,
        staraudit_u8=staraudit_u8,
        calibration_audit=cal_audit,
    )
