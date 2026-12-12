"""
Background glow (light pollution and vignetting) estimator and remover for TrueSky.

Masks out extended galaxies/nebulae (sep segmentation map at 1.5 sigma dilated
by 25 px) plus compact stars and trails, fits a coarse smooth 2D sky model
via photutils Background2D (box size ~ image_size / 8), subtracts it, and
balances all color channels to a common neutral sky floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import cv2
import numpy as np
import sep
from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground

from .loader import to_luminance


@dataclass
class BackgroundResult:
    """Output of the background glow removal and sky color balance step."""

    image: np.ndarray            # Background-subtracted, color-balanced image, float32 [0, 1]
    model: np.ndarray            # Fitted 2D/3D smooth background model, float32
    model_lum: np.ndarray        # Luminance of background model (H, W), float32
    pedestal: float              # Neutral sky floor added back
    unevenness_before: float     # (max - min) / median of the fitted model
    unevenness_after: float      # (max - min) / median of residual background after subtraction
    brightest_side: str          # Which region/side had the strongest glow
    brightest_pct: float         # Percentage brighter than the rest of the sky
    method: str                  # "classic" or "graxpert"
    method_label: str            # Human-readable UI label
    channel_floors_before: list[float] = field(default_factory=list)
    channel_floors_after: list[float] = field(default_factory=list)
    source_mask: np.ndarray | None = None  # Mask of stars/galaxies excluded from background fit


def _build_source_mask(lum: np.ndarray, extra_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Build an extended-source + star mask using a coarse sep background and
    segmentation map at 1.5 sigma dilated by 25 px so galaxy halos are preserved.
    """
    arr = np.ascontiguousarray(lum, dtype=np.float32)
    h, w = arr.shape
    # Coarse grid (~1/6 of image) prevents sep.Background from absorbing large galaxies
    bw = max(64, int(round(w / 6.0)))
    bh = max(64, int(round(h / 6.0)))
    bkg = sep.Background(arr, bw=bw, bh=bh, fw=3, fh=3)
    data_sub = arr - bkg.back()
    rms = float(bkg.globalrms)
    if rms <= 1e-7:
        rms = float(1.4826 * np.median(np.abs(data_sub - np.median(data_sub))))
    rms = max(rms, 1e-6)

    sep.set_extract_pixstack(max(500000, h * w // 3))
    sep.set_sub_object_limit(100000)
    # deblend_cont=1.0 skips sub-object deblending since we only need the binary mask
    objects, segmap = sep.extract(
        data_sub,
        thresh=1.5,
        err=rms,
        minarea=10,
        deblend_cont=1.0,
        segmentation_map=True,
    )

    mask_u8 = (segmap > 0).astype(np.uint8) * 255

    # Also mask smaller compact stars down to 5 px at 2.5 sigma
    compact = sep.extract(data_sub, thresh=2.5, err=rms, minarea=5, deblend_cont=1.0)
    for obj in compact:
        cx = int(round(float(obj["x"])))
        cy = int(round(float(obj["y"])))
        ax1 = max(4, int(round(float(obj["a"]) * 3.0)))
        ax2 = max(4, int(round(float(obj["b"]) * 3.0)))
        angle_deg = float(np.degrees(obj["theta"]))
        cv2.ellipse(mask_u8, (cx, cy), (ax1, ax2), angle_deg, 0, 360, 255, -1)

    # Dilate source segmentation map by 25 px to protect faint outer galaxy halos
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    mask_u8 = cv2.dilate(mask_u8, dil_kernel)

    mask = mask_u8 > 0
    if extra_mask is not None:
        mask = mask | extra_mask
    return mask


def _fit_classic_2d(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fit a smooth 2D sky model to one channel using photutils Background2D."""
    h, w = channel.shape
    box_h = max(32, int(round(h / 8.0)))
    box_w = max(32, int(round(w / 8.0)))

    coverage_mask = mask.copy()
    if float(np.mean(coverage_mask)) > 0.85:
        coverage_mask[:] = False

    bkg = Background2D(
        channel.astype(np.float32),
        box_size=(box_h, box_w),
        filter_size=(3, 3),
        sigma_clip=SigmaClip(sigma=3.0),
        bkg_estimator=MedianBackground(),
        mask=coverage_mask,
        exclude_percentile=92.0,
    )
    return bkg.background.astype(np.float32)


def _try_graxpert(img: np.ndarray) -> np.ndarray | None:
    """Attempt optional GraXpert AI background extraction."""
    if importlib.util.find_spec("graxpert") is None:
        return None
    try:
        import graxpert  # type: ignore

        if hasattr(graxpert, "extract_background"):
            res = graxpert.extract_background(img)
            if isinstance(res, np.ndarray) and res.shape == img.shape:
                return res.astype(np.float32)
    except Exception:
        return None
    return None


def _analyze_gradient_direction(model_lum: np.ndarray) -> tuple[str, float]:
    """Identify which side or corner of the sky model is brightest and by what percentage."""
    h, w = model_lum.shape
    h3, w3 = max(1, h // 3), max(1, w // 3)

    regions = {
        "top": model_lum[:h3, :],
        "bottom": model_lum[-h3:, :],
        "left": model_lum[:, :w3],
        "right": model_lum[:, -w3:],
        "top-left corner": model_lum[:h3, :w3],
        "top-right corner": model_lum[:h3, -w3:],
        "bottom-left corner": model_lum[-h3:, :w3],
        "bottom-right corner": model_lum[-h3:, -w3:],
    }

    region_means = {name: float(np.mean(vals)) for name, vals in regions.items()}
    best_corner = max(
        ("top-left corner", "top-right corner", "bottom-left corner", "bottom-right corner"),
        key=lambda k: region_means[k],
    )
    best_side = max(("top", "bottom", "left", "right"), key=lambda k: region_means[k])

    if region_means[best_corner] > region_means[best_side] * 1.03:
        brightest_name = best_corner
        brightest_mean = region_means[best_corner]
    else:
        brightest_name = best_side
        brightest_mean = region_means[best_side]

    overall_med = float(np.median(model_lum))
    dark_baseline = float(np.percentile(model_lum, 25))
    denom = max(dark_baseline, overall_med * 0.5, 1e-6)
    pct = max(0.0, (brightest_mean - overall_med) / denom * 100.0)
    return brightest_name, round(pct, 1)


def _compute_unevenness(model_lum: np.ndarray) -> float:
    """Compute (max - min) / median of a background model safely."""
    med = float(np.median(model_lum))
    if med <= 1e-6:
        return 0.0
    return float((np.max(model_lum) - np.min(model_lum)) / med)


def _low5_floor(arr_2d: np.ndarray) -> float:
    """Return the median of the lowest 5% of a 2D array."""
    low5 = np.percentile(arr_2d, 5.0)
    return float(np.median(arr_2d[arr_2d <= low5]))


def remove_background(
    img: np.ndarray,
    extra_mask: np.ndarray | None = None,
    use_graxpert: bool = True,
) -> BackgroundResult:
    """
    Estimate and subtract smooth sky background glow, then balance all color
    channels to a common neutral sky floor without eating galaxy halos.
    """
    lum = to_luminance(img)
    source_mask = _build_source_mask(lum, extra_mask=extra_mask)

    method = "classic"
    method_label = "Background: classic method"

    if use_graxpert:
        gx_out = _try_graxpert(img)
        if gx_out is not None:
            method = "graxpert"
            method_label = "Background: GraXpert AI"
            model = (img.astype(np.float32) - gx_out).astype(np.float32)
            model_lum = to_luminance(model)
            pedestal = max(0.0005, _low5_floor(model_lum))
            cleaned = np.clip(gx_out + pedestal, 0.0, 1.0).astype(np.float32)
            uneven_before = _compute_unevenness(model_lum)
            after_model_lum = _fit_classic_2d(to_luminance(cleaned), source_mask)
            uneven_after = _compute_unevenness(after_model_lum)
            side, pct = _analyze_gradient_direction(model_lum)
            return BackgroundResult(
                image=cleaned,
                model=model,
                model_lum=model_lum,
                pedestal=pedestal,
                unevenness_before=round(uneven_before, 4),
                unevenness_after=round(uneven_after, 4),
                brightest_side=side,
                brightest_pct=pct,
                method=method,
                method_label=method_label,
                source_mask=source_mask,
            )

    if img.ndim == 2:
        model = _fit_classic_2d(img, source_mask)
        floor_b = _low5_floor(model)
        pedestal = max(0.0005, floor_b)
        cleaned = np.clip(img.astype(np.float32) - model + pedestal, 0.0, 1.0).astype(np.float32)
        model_lum = model
        floors_before = [round(floor_b, 6)]
        after_model = _fit_classic_2d(cleaned, source_mask)
        floors_after = [round(_low5_floor(after_model), 6)]
    elif img.ndim == 3 and img.shape[2] == 3:
        models = [_fit_classic_2d(img[:, :, c], source_mask) for c in range(3)]
        model = np.stack(models, axis=2).astype(np.float32)
        model_lum = to_luminance(model)

        floors_before_raw = [_low5_floor(mc) for mc in models]
        floors_before = [round(v, 6) for v in floors_before_raw]
        pedestal = max(0.0005, float(np.min(floors_before_raw)))

        cleaned_channels = [
            img[:, :, c].astype(np.float32) - models[c] + pedestal
            for c in range(3)
        ]
        cleaned = np.clip(np.stack(cleaned_channels, axis=2), 0.0, 1.0).astype(np.float32)
        floors_after = [
            round(_low5_floor(_fit_classic_2d(cleaned[:, :, c], source_mask)), 6)
            for c in range(3)
        ]
    else:
        raise ValueError(f"Expected 2D or 3-channel image, got shape {img.shape}")

    uneven_before = _compute_unevenness(model_lum)
    after_model_lum = _fit_classic_2d(to_luminance(cleaned), source_mask)
    uneven_after = _compute_unevenness(after_model_lum)
    side, pct = _analyze_gradient_direction(model_lum)

    return BackgroundResult(
        image=cleaned,
        model=model,
        model_lum=model_lum,
        pedestal=pedestal,
        unevenness_before=round(uneven_before, 4),
        unevenness_after=round(uneven_after, 4),
        brightest_side=side,
        brightest_pct=pct,
        method=method,
        method_label=method_label,
        channel_floors_before=floors_before,
        channel_floors_after=floors_after,
        source_mask=source_mask,
    )
