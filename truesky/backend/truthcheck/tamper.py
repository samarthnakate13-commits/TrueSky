"""
Tamper test for TrueSky Truth Check.

Proves the Truth Check actually detects tampering rather than rubber-stamping:
takes the cleaned linear image, injects 5 fake Gaussian stars at deterministic
random positions, dims 5 real stars by 80%, and runs Truth Check against the
original star list to verify all 5 fake stars and all 5 dimmed stars are caught.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial import cKDTree

from truesky.backend.pipeline.loader import to_luminance
from .stars import DetectedStars, detect_stars
from .audit import StarAuditResult, audit_stars, build_trail_verification_mask


@dataclass
class TamperTestResult:
    """Verification result proving Truth Check catches injected and dimmed stars."""

    fake_stars_injected: int
    fake_stars_caught: int
    dimmed_stars_applied: int
    dimmed_stars_caught: int
    fake_coords: list[tuple[float, float]]
    dimmed_coords: list[tuple[float, float]]
    audit: StarAuditResult
    passed: bool
    summary: str


def _pick_dim_targets(
    after_stars: DetectedStars,
    before_stars: DetectedStars,
    trail_mask: np.ndarray | None,
    h: int,
    w: int,
    count: int = 5,
    seed: int = 12345,
) -> list[tuple[float, float, float, float]]:
    """Select `count` well-isolated real matched stars suitable for 80% dimming."""
    if len(after_stars.x) == 0 or len(before_stars.x) == 0:
        return []

    # Only pick stars that were cleanly matched in before & after and outside trails
    tree_b = cKDTree(np.column_stack([before_stars.x, before_stars.y]))
    dists_b, _ = tree_b.query(np.column_stack([after_stars.x, after_stars.y]), k=1)

    all_after_xy = np.column_stack([after_stars.x, after_stars.y])
    tree_self = cKDTree(all_after_xy)

    candidates = []
    for i in range(len(after_stars.x)):
        x = float(after_stars.x[i])
        y = float(after_stars.y[i])
        if dists_b[i] > 1.5:
            continue
        if x < 30 or x > w - 30 or y < 30 or y > h - 30:
            continue
        if trail_mask is not None and trail_mask[int(round(y)), int(round(x))]:
            continue
        # Ensure no neighbor star within 18 px so dimming one star doesn't hit another
        if len(all_after_xy) > 1:
            d_nbrs, _ = tree_self.query([x, y], k=2)
            if d_nbrs[1] < 18.0:
                continue
        candidates.append((float(after_stars.flux[i]), x, y, float(after_stars.size[i])))

    if not candidates:
        return []

    # Sort by flux and pick from upper-middle brightness so they are unambiguously stars
    candidates.sort(key=lambda item: item[0], reverse=True)
    pool = candidates[: max(count * 3, min(len(candidates), 40))]
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
    return [(pool[idx][1], pool[idx][2], pool[idx][3], pool[idx][0]) for idx in chosen_idx]


def run_tamper_test(
    cleaned_linear: np.ndarray,
    before_stars: DetectedStars,
    after_stars: DetectedStars,
    pedestal: float,
    trail_mask: np.ndarray | None = None,
    seed: int = 12345,
) -> TamperTestResult:
    """
    Paste 5 fake stars and dim 5 real stars by 80% on the cleaned image,
    then verify Truth Check catches all 5 invented and all 5 dimmed stars.
    """
    rng = np.random.default_rng(seed)
    tampered = cleaned_linear.astype(np.float32, copy=True)
    h, w = tampered.shape[:2]
    is_color = tampered.ndim == 3 and tampered.shape[2] == 3

    # Ensure tamper targets stay outside the dilated trail verification zone
    trail_zone, _ = build_trail_verification_mask(trail_mask, before_stars)

    # 1. Dim 5 real stars by 80% around local sky background
    dim_targets = _pick_dim_targets(after_stars, before_stars, trail_zone, h, w, count=5, seed=seed)
    dimmed_coords: list[tuple[float, float]] = []
    yy, xx = np.mgrid[0:h, 0:w]

    for sx, sy, s_size, _ in dim_targets:
        rad = max(7.0, min(16.0, s_size * 2.2))
        x0, x1 = max(0, int(math.floor(sx - rad - 3))), min(w, int(math.ceil(sx + rad + 4)))
        y0, y1 = max(0, int(math.floor(sy - rad - 3))), min(h, int(math.ceil(sy + rad + 4)))
        px = xx[y0:y1, x0:x1] - sx
        py = yy[y0:y1, x0:x1] - sy
        dist = np.hypot(px, py)
        # Smooth dimming weight: 1.0 inside core, tapering smoothly to 0 at rad+2
        weight = np.clip(1.0 - np.maximum(dist - rad * 0.65, 0.0) / max(rad * 0.45, 1.5), 0.0, 1.0)

        # Estimate local sky floor from ring just outside the star
        ring = (dist >= rad * 0.85) & (dist <= rad + 2.5)
        if is_color:
            for c in range(3):
                patch = tampered[y0:y1, x0:x1, c]
                sky_c = float(np.median(patch[ring])) if np.any(ring) else float(pedestal)
                dimmed_patch = sky_c + 0.20 * (patch - sky_c)
                tampered[y0:y1, x0:x1, c] = np.clip(weight * dimmed_patch + (1.0 - weight) * patch, 0.0, 1.0)
        else:
            patch = tampered[y0:y1, x0:x1]
            sky_val = float(np.median(patch[ring])) if np.any(ring) else float(pedestal)
            dimmed_patch = sky_val + 0.20 * (patch - sky_val)
            tampered[y0:y1, x0:x1] = np.clip(weight * dimmed_patch + (1.0 - weight) * patch, 0.0, 1.0)

        dimmed_coords.append((round(sx, 1), round(sy, 1)))

    # 2. Paste 5 fake Gaussian stars at random empty positions
    existing_xy = np.column_stack([after_stars.x, after_stars.y]) if len(after_stars.x) > 0 else np.zeros((0, 2))
    if len(before_stars.x) > 0:
        before_xy = np.column_stack([before_stars.x, before_stars.y])
        avoid_xy = np.vstack([existing_xy, before_xy]) if len(existing_xy) > 0 else before_xy
    else:
        avoid_xy = existing_xy

    fake_coords: list[tuple[float, float]] = []
    peak_amp = float(np.clip(max(0.22, 35.0 * after_stars.global_rms), 0.15, 0.75))
    sigma_fake = 2.0

    attempts = 0
    while len(fake_coords) < 5 and attempts < 10000:
        attempts += 1
        fx = float(rng.uniform(35, w - 35))
        fy = float(rng.uniform(35, h - 35))
        if trail_zone is not None and trail_zone[int(round(fy)), int(round(fx))]:
            continue
        if len(avoid_xy) > 0:
            if np.min(np.hypot(avoid_xy[:, 0] - fx, avoid_xy[:, 1] - fy)) < 18.0:
                continue
        if fake_coords:
            f_arr = np.asarray(fake_coords)
            if np.min(np.hypot(f_arr[:, 0] - fx, f_arr[:, 1] - fy)) < 25.0:
                continue

        r_box = 10
        x0, x1 = max(0, int(round(fx)) - r_box), min(w, int(round(fx)) + r_box + 1)
        y0, y1 = max(0, int(round(fy)) - r_box), min(h, int(round(fy)) + r_box + 1)
        gx = xx[y0:y1, x0:x1] - fx
        gy = yy[y0:y1, x0:x1] - fy
        gauss = peak_amp * np.exp(-0.5 * (gx ** 2 + gy ** 2) / (sigma_fake ** 2)).astype(np.float32)

        if is_color:
            tampered[y0:y1, x0:x1, :] = np.clip(tampered[y0:y1, x0:x1, :] + gauss[:, :, None], 0.0, 1.0)
        else:
            tampered[y0:y1, x0:x1] = np.clip(tampered[y0:y1, x0:x1] + gauss, 0.0, 1.0)
        fake_coords.append((round(fx, 1), round(fy, 1)))

    # 3. Run Truth Check on the tampered image against before_stars
    tampered_stars = detect_stars(
        tampered,
        rms_override=before_stars.global_rms,
    )
    tampered_audit = audit_stars(before_stars, tampered_stars, trail_mask=trail_mask)

    # Verify how many of the exact 5 fake and 5 dimmed stars were flagged
    invented_xy = np.array([(s.x, s.y) for s in tampered_audit.invented_stars], dtype=np.float32)
    fake_caught = 0
    if len(invented_xy) > 0:
        for fx, fy in fake_coords:
            if np.min(np.hypot(invented_xy[:, 0] - fx, invented_xy[:, 1] - fy)) <= 2.5:
                fake_caught += 1

    flagged_dim_xy = np.array(
        [(s.x, s.y) for s in (tampered_audit.changed_stars + tampered_audit.removed_stars)],
        dtype=np.float32,
    )
    dimmed_caught = 0
    if len(flagged_dim_xy) > 0:
        for dx, dy in dimmed_coords:
            if np.min(np.hypot(flagged_dim_xy[:, 0] - dx, flagged_dim_xy[:, 1] - dy)) <= 2.5:
                dimmed_caught += 1

    passed = (fake_caught == len(fake_coords)) and (dimmed_caught == len(dimmed_coords)) and len(fake_coords) == 5 and len(dimmed_coords) == 5
    summary = (
        f"Tamper test: {fake_caught}/{len(fake_coords)} fake stars caught, "
        f"{dimmed_caught}/{len(dimmed_coords)} dimmed stars caught."
    )

    return TamperTestResult(
        fake_stars_injected=len(fake_coords),
        fake_stars_caught=fake_caught,
        dimmed_stars_applied=len(dimmed_coords),
        dimmed_stars_caught=dimmed_caught,
        fake_coords=fake_coords,
        dimmed_coords=dimmed_coords,
        audit=tampered_audit,
        passed=passed,
        summary=summary,
    )
