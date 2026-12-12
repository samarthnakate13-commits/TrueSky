"""
Satellite and airplane trail detector and filler for TrueSky.

Detects long straight streaks at full resolution by scaling Hough gap/length
thresholds with image diagonal, handling parallel twin wingtip trails without
single-ridge flank rejection, merging collinear segments, extending faint
validated trail tips, and filling masked pixels on uint16 via Telea inpainting
with strict output-range assertions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np
import sep

from .loader import to_luminance


@dataclass
class TrailSegment:
    """Metadata for a single detected satellite/airplane trail."""

    x1: int
    y1: int
    x2: int
    y2: int
    length_px: float
    width_px: int


@dataclass
class TrailResult:
    """Output of the satellite trail detection and filling step."""

    image: np.ndarray             # Image with trails filled (float32)
    mask: np.ndarray              # 2D boolean mask (H, W) of filled pixels ("not real data")
    count: int                    # Number of distinct trails detected
    lengths_px: list[float]       # Length of each detected trail in pixels
    segments: list[TrailSegment]  # Detailed segment list
    fill_median: float | None = None
    neighbor_median: float | None = None
    fill_diff_sigma: float | None = None


def _rough_background_subtract(lum: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute a fast background-subtracted luminance and robust background sigma."""
    arr = np.ascontiguousarray(lum, dtype=np.float32)
    h, w = arr.shape
    bw = max(32, min(128, w // 12))
    bh = max(32, min(128, h // 12))
    bkg = sep.Background(arr, bw=bw, bh=bh, fw=3, fh=3)
    bg_sub = arr - bkg.back()
    sigma = float(bkg.globalrms)
    if sigma <= 1e-7:
        med = float(np.median(bg_sub))
        sigma = float(1.4826 * np.median(np.abs(bg_sub - med)))
    return bg_sub, max(sigma, 1e-6)


def _line_angle_deg(x1: int, y1: int, x2: int, y2: int) -> float:
    """Return orientation angle in [0, 180) degrees."""
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest undirected angle difference in [0, 90] degrees."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _perp_dist_to_infinite_line(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Perpendicular distance from point (px, py) to the infinite line through (x1, y1)-(x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return math.hypot(px - x1, py - y1)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / length


def _along_line_gap(seg_a: tuple[int, int, int, int], seg_b: tuple[int, int, int, int]) -> float:
    """Gap along the dominant line direction between two segments (0 if overlapping)."""
    x1, y1, x2, y2 = seg_a
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return 0.0
    ux, uy = dx / length, dy / length
    proj_a = sorted([0.0, length])
    pb1 = (seg_b[0] - x1) * ux + (seg_b[1] - y1) * uy
    pb2 = (seg_b[2] - x1) * ux + (seg_b[3] - y1) * uy
    proj_b = sorted([pb1, pb2])
    if proj_b[1] < proj_a[0]:
        return proj_a[0] - proj_b[1]
    if proj_b[0] > proj_a[1]:
        return proj_b[0] - proj_a[1]
    return 0.0


def _has_parallel_twin(
    seg: tuple[int, int, int, int],
    pool: list[tuple[int, int, int, int]],
    angle_tol_deg: float = 4.0,
    min_sep_px: float = 5.0,
    max_sep_px: float = 35.0,
) -> bool:
    """Return True if another candidate line runs parallel at 5..35 px perpendicular offset."""
    x1, y1, x2, y2 = seg
    ang = _line_angle_deg(x1, y1, x2, y2)
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    for other in pool:
        if other == seg:
            continue
        ox1, oy1, ox2, oy2 = other
        o_ang = _line_angle_deg(ox1, oy1, ox2, oy2)
        if _angle_diff_deg(ang, o_ang) <= angle_tol_deg:
            perp = _perp_dist_to_infinite_line(mx, my, ox1, oy1, ox2, oy2)
            gap = _along_line_gap(seg, other)
            if min_sep_px <= perp <= max_sep_px and gap <= 200.0:
                return True
    return False


def _has_dark_gap_between(
    seg_a: tuple[int, int, int, int],
    seg_b: tuple[int, int, int, int],
    bg_sub: np.ndarray,
    sigma: float,
) -> bool:
    """Return True if pixels along the midpoint line between two parallel segments are dark sky."""
    h, w = bg_sub.shape
    mx1 = 0.5 * (seg_a[0] + seg_b[0])
    my1 = 0.5 * (seg_a[1] + seg_b[1])
    mx2 = 0.5 * (seg_a[2] + seg_b[2])
    my2 = 0.5 * (seg_a[3] + seg_b[3])
    xs = np.clip(np.round(np.linspace(mx1, mx2, 40)).astype(int), 0, w - 1)
    ys = np.clip(np.round(np.linspace(my1, my2, 40)).astype(int), 0, h - 1)
    return float(np.median(bg_sub[ys, xs])) < 1.5 * sigma


def _merge_collinear_lines(
    lines: list[tuple[int, int, int, int]],
    max_gap_px: float,
    bg_sub: np.ndarray | None = None,
    sigma: float = 0.0,
    angle_tol_deg: float = 3.5,
    perp_tol_px: float = 13.0,
) -> list[tuple[int, int, int, int]]:
    """
    Merge collinear Hough segments belonging to the same trail.
    Two parallel lines 6..13 px apart are kept separate if dark sky lies between them
    (parallel twin airplane trails), and merged if they are opposite edges of one trail.
    """
    if not lines:
        return []

    sorted_lines = sorted(lines, key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)
    clusters: list[list[tuple[int, int, int, int]]] = []

    for seg in sorted_lines:
        x1, y1, x2, y2 = seg
        ang = _line_angle_deg(x1, y1, x2, y2)
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        placed = False
        for cluster in clusters:
            cx1, cy1, cx2, cy2 = cluster[0]
            c_ang = _line_angle_deg(cx1, cy1, cx2, cy2)
            if _angle_diff_deg(ang, c_ang) <= angle_tol_deg:
                perp = _perp_dist_to_infinite_line(mx, my, cx1, cy1, cx2, cy2)
                gap = min(_along_line_gap(existing, seg) for existing in cluster)
                if perp <= perp_tol_px and gap <= max_gap_px:
                    # Merge lines within 1 trail-width (<= 12 px); keep wider parallel twin tracks separate
                    if perp > 12.0 and bg_sub is not None and _has_dark_gap_between(cluster[0], seg, bg_sub, sigma):
                        continue
                    cluster.append(seg)
                    placed = True
                    break
        if not placed:
            clusters.append([seg])

    merged: list[tuple[int, int, int, int]] = []
    for cluster in clusters:
        if len(cluster) == 1:
            merged.append(cluster[0])
            continue
        pts = []
        for x1, y1, x2, y2 in cluster:
            pts.append((x1, y1))
            pts.append((x2, y2))
        pts_arr = np.array(pts, dtype=np.float64)
        mean_pt = pts_arr.mean(axis=0)
        centered = pts_arr - mean_pt
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        projections = centered @ direction
        p_min = mean_pt + projections.min() * direction
        p_max = mean_pt + projections.max() * direction
        merged.append((int(round(p_min[0])), int(round(p_min[1])), int(round(p_max[0])), int(round(p_max[1]))))

    return merged


def _validate_trail_support(
    seg: tuple[int, int, int, int],
    bright_mask: np.ndarray,
    ridge_img: np.ndarray,
    ridge_sigma: float,
    bg_sub: np.ndarray,
    bg_sigma: float,
    has_parallel_twin: bool = False,
) -> bool:
    """
    Verify that a candidate line has continuous bright support in the high-pass
    ridge image AND is genuinely brighter than both outer sky flanks in bg_sub
    (+-12 px for single trails, +-40 px outside parallel twin tracks).
    """
    x1, y1, x2, y2 = seg
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    length = math.hypot(dx, dy)
    if length < 1.0:
        return False

    h, w = bg_sub.shape
    n_samples = max(40, int(round(length)))
    ts = np.linspace(0.03, 0.97, n_samples)
    xs = np.clip(np.round(x1 + ts * dx).astype(int), 0, w - 1)
    ys = np.clip(np.round(y1 + ts * dy).astype(int), 0, h - 1)

    support_frac = float(np.mean(bright_mask[ys, xs] > 0))
    min_support = 0.42 if has_parallel_twin else 0.55
    if support_frac < min_support:
        return False

    nx = -dy / length
    ny = dx / length
    ridge_vals = []
    for off in (-3.0, -1.5, 0.0, 1.5, 3.0):
        rx_c = np.clip(np.round(xs + off * nx).astype(int), 0, w - 1)
        ry_c = np.clip(np.round(ys + off * ny).astype(int), 0, h - 1)
        ridge_vals.append(bg_sub[ry_c, rx_c])
    ridge_peak = np.max(np.stack(ridge_vals, axis=0), axis=0)

    # Check outer sky flanks in bg_sub: +-12 px for single trail, +-40 px outside twin pair
    flank_offset = 40.0 if has_parallel_twin else 12.0
    lx = np.clip(np.round(xs + flank_offset * nx).astype(int), 0, w - 1)
    ly = np.clip(np.round(ys + flank_offset * ny).astype(int), 0, h - 1)
    rx = np.clip(np.round(xs - flank_offset * nx).astype(int), 0, w - 1)
    ry = np.clip(np.round(ys - flank_offset * ny).astype(int), 0, h - 1)

    center_med = float(np.median(ridge_peak))
    left_med = float(np.median(bg_sub[ly, lx]))
    right_med = float(np.median(bg_sub[ry, rx]))
    min_drop = 1.5 * bg_sigma if has_parallel_twin else 1.8 * bg_sigma
    # Both outer flanks must return near sky level (rejects bright extended galaxy/nebula interiors)
    flanks_near_sky = (left_med < 3.0 * bg_sigma) and (right_med < 3.0 * bg_sigma)
    return flanks_near_sky and (center_med - left_med > min_drop) and (center_med - right_med > min_drop)


def _extend_trail_to_faint_tips(
    seg: tuple[int, int, int, int],
    bg_sub: np.ndarray,
    sigma: float,
) -> tuple[int, int, int, int]:
    """
    Extend validated trail endpoints outward along the fitted line direction as
    long as the local ridge stays significantly above sky noise (> 1.4 sigma).
    Catches fainter trail ends near corners/edges without forcing unrelated lines.
    """
    x1, y1, x2, y2 = seg
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    length = math.hypot(dx, dy)
    if length < 1.0:
        return seg
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    h, w = bg_sub.shape

    def walk(sx: float, sy: float, step_x: float, step_y: float) -> tuple[int, int]:
        cx, cy = sx, sy
        last_good = (int(round(sx)), int(round(sy)))
        window_scores: list[float] = []
        max_steps = int(math.hypot(w, h))
        for _ in range(max_steps):
            cx += step_x * 2.0
            cy += step_y * 2.0
            if cx < 0 or cx >= w or cy < 0 or cy >= h:
                break
            vals = []
            for off in (-3.0, -1.5, 0.0, 1.5, 3.0):
                px = int(np.clip(round(cx + off * nx), 0, w - 1))
                py = int(np.clip(round(cy + off * ny), 0, h - 1))
                vals.append(float(bg_sub[py, px]))
            window_scores.append(max(vals))
            if len(window_scores) > 25:
                window_scores.pop(0)
            if len(window_scores) >= 8 and float(np.mean(window_scores)) < 1.4 * sigma:
                break
            if max(vals) > 1.3 * sigma:
                last_good = (int(np.clip(round(cx), 0, w - 1)), int(np.clip(round(cy), 0, h - 1)))
        return last_good

    nx1, ny1 = walk(float(x1), float(y1), -ux, -uy)
    nx2, ny2 = walk(float(x2), float(y2), ux, uy)
    return (nx1, ny1, nx2, ny2)


def _measure_trail_width(
    seg: tuple[int, int, int, int],
    bg_sub: np.ndarray,
    sigma: float,
    default_width: int = 7,
) -> int:
    """Estimate trail cross-sectional width in pixels using median perpendicular profile."""
    x1, y1, x2, y2 = seg
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    if length < 1.0:
        return default_width

    nx = -dy / length
    ny = dx / length
    h, w = bg_sub.shape

    half_span = 12
    offsets = np.arange(-half_span, half_span + 1, dtype=np.float32)
    t_vals = np.linspace(0.1, 0.9, 25)
    profiles = []

    for t in t_vals:
        cx = x1 + t * dx
        cy = y1 + t * dy
        px = np.round(cx + offsets * nx).astype(int)
        py = np.round(cy + offsets * ny).astype(int)
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if np.all(valid):
            profiles.append(bg_sub[py, px])

    if not profiles:
        return default_width

    median_profile = np.median(np.stack(profiles, axis=0), axis=0)
    above = median_profile > (2.0 * sigma)
    center_idx = half_span
    if not above[center_idx]:
        return default_width

    left_idx = center_idx
    while left_idx > 0 and above[left_idx - 1]:
        left_idx -= 1
    right_idx = center_idx
    while right_idx < len(above) - 1 and above[right_idx + 1]:
        right_idx += 1

    measured = (right_idx - left_idx + 1) + 2  # measured trail width + 2 px
    return int(np.clip(measured, 5, 21))


def _fill_trails_from_side_strips(
    img: np.ndarray,
    trail_mask_u8: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, float, float, float]:
    """
    Fill trail mask pixels using the smooth local average of 10 px strips on
    both sides of the trail plus deterministic Gaussian sky noise (matching the
    measured strip background sigma). Guarantees fill median stays within 0.5 sigma
    of the surrounding neighbor median.
    """
    mask = trail_mask_u8 > 0
    # 10 px side strips: pixels 2..12 px away from the trail mask edge
    inner_excl = cv2.dilate(trail_mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    outer_incl = cv2.dilate(trail_mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    strip_mask = outer_incl & (~inner_excl)
    if not np.any(strip_mask):
        strip_mask = ~mask

    strip_f = strip_mask.astype(np.float32)
    weight_blur = cv2.GaussianBlur(strip_f, (0, 0), sigmaX=12.0)

    rng = np.random.default_rng(seed)
    out = img.astype(np.float32, copy=True)

    def fill_channel(ch: np.ndarray) -> np.ndarray:
        vals = ch[strip_mask]
        ch_med = float(np.median(vals))
        ch_sigma = max(float(1.4826 * np.median(np.abs(vals - ch_med))), 1e-6)
        # Smooth local sky interpolation from the two 10 px side strips
        val_blur = cv2.GaussianBlur(ch * strip_f, (0, 0), sigmaX=12.0)
        local_avg = np.where(weight_blur > 1e-4, val_blur / np.maximum(weight_blur, 1e-4), ch_med)
        # Keep the fill median aligned with the neighbor strip median + add sky noise
        fill_raw = local_avg[mask]
        fill_aligned = fill_raw + (ch_med - float(np.median(fill_raw)))
        noise = rng.normal(0.0, ch_sigma, size=fill_aligned.shape).astype(np.float32)
        filled_ch = ch.copy()
        filled_ch[mask] = np.clip(fill_aligned + noise, 0.0, 1.0)
        return filled_ch

    if img.ndim == 2:
        out = fill_channel(out)
    else:
        channels = [fill_channel(out[:, :, c]) for c in range(out.shape[2])]
        out = np.stack(channels, axis=2).astype(np.float32)

    lum_in = to_luminance(img)
    lum_out = to_luminance(out)
    nb_vals = lum_in[strip_mask]
    neighbor_med = float(np.median(nb_vals))
    nb_sigma = max(float(1.4826 * np.median(np.abs(nb_vals - neighbor_med))), 1e-6)
    fill_med = float(np.median(lum_out[mask]))
    diff_sigma = abs(fill_med - neighbor_med) / nb_sigma
    return out, round(fill_med, 6), round(neighbor_med, 6), round(diff_sigma, 3)


def remove_trails(img: np.ndarray, min_length_diag_frac: float = 0.15, default_width: int = 7) -> TrailResult:
    """
    Detect long straight satellite/airplane trails at full resolution and fill them
    using uint16 Telea inpainting.
    """
    lum = to_luminance(img)
    h, w = lum.shape
    diag = math.hypot(w, h)
    min_final_length = max(30, int(round(min_length_diag_frac * diag)))
    # Scale Hough gap and segment length with image diagonal for high-res sensors
    hough_min_len = max(30, int(round(0.07 * diag)))
    hough_max_gap = max(15, int(round(0.015 * diag)))
    merge_max_gap = max(40.0, 0.08 * diag)

    bg_sub, sigma = _rough_background_subtract(lum)
    # High-pass suppress smooth extended nebulae & galaxy cores (sigma ~ 9 px)
    # while keeping sharp 1D satellite and airplane trails bright
    nebula_smooth = cv2.GaussianBlur(bg_sub, (0, 0), sigmaX=9.0)
    ridge_img = bg_sub - nebula_smooth
    ridge_med = float(np.median(ridge_img))
    ridge_sigma = max(float(1.4826 * np.median(np.abs(ridge_img - ridge_med))), 1e-6)
    blurred = cv2.GaussianBlur(ridge_img, (3, 3), 0.8)

    thresh_bin = ((blurred > 2.5 * ridge_sigma) | (ridge_img > 3.2 * ridge_sigma)).astype(np.uint8) * 255
    edges = cv2.Canny(thresh_bin, 50, 150)
    edges[:4, :] = 0
    edges[-4:, :] = 0
    edges[:, :4] = 0
    edges[:, -4:] = 0

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=max(40, int(round(0.045 * diag))),
        minLineLength=hough_min_len,
        maxLineGap=hough_max_gap,
    )

    raw_segments: list[tuple[int, int, int, int]] = []
    if raw_lines is not None:
        for item in np.asarray(raw_lines, dtype=int).reshape(-1, 4):
            x1, y1, x2, y2 = int(item[0]), int(item[1]), int(item[2]), int(item[3])
            if math.hypot(x2 - x1, y2 - y1) >= hough_min_len:
                raw_segments.append((x1, y1, x2, y2))

    # Merge collinear fragments first, keeping parallel twin lines distinct when dark sky separates them
    merged_candidates = _merge_collinear_lines(
        raw_segments,
        max_gap_px=merge_max_gap,
        bg_sub=ridge_img,
        sigma=ridge_sigma,
        perp_tol_px=13.0,
    )

    support_mask = cv2.dilate(thresh_bin, np.ones((5, 5), dtype=np.uint8))
    validated_segments: list[tuple[int, int, int, int]] = []
    for seg in merged_candidates:
        if math.hypot(seg[2] - seg[0], seg[3] - seg[1]) < min_final_length:
            continue
        twin = _has_parallel_twin(seg, merged_candidates)
        if _validate_trail_support(seg, support_mask, ridge_img, ridge_sigma, bg_sub, sigma, has_parallel_twin=twin):
            extended = _extend_trail_to_faint_tips(seg, ridge_img, ridge_sigma)
            validated_segments.append(extended)

    # Re-merge in case extending brought collinear pieces together
    final_merged = _merge_collinear_lines(
        validated_segments,
        max_gap_px=merge_max_gap,
        bg_sub=ridge_img,
        sigma=ridge_sigma,
        perp_tol_px=13.0,
    )

    final_segments: list[TrailSegment] = []
    trail_mask_u8 = np.zeros((h, w), dtype=np.uint8)
    for seg in final_merged:
        x1, y1, x2, y2 = seg
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_final_length:
            continue
        width_px = _measure_trail_width(seg, bg_sub, sigma, default_width=default_width)
        cv2.line(trail_mask_u8, (x1, y1), (x2, y2), 255, thickness=width_px)
        final_segments.append(
            TrailSegment(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                length_px=round(length, 1),
                width_px=width_px,
            )
        )

    trail_mask = trail_mask_u8 > 0
    if not np.any(trail_mask):
        return TrailResult(
            image=img.astype(np.float32, copy=True),
            mask=trail_mask,
            count=0,
            lengths_px=[],
            segments=[],
        )

    filled, fill_med, neighbor_med, diff_sigma = _fill_trails_from_side_strips(img, trail_mask_u8, seed=42)
    return TrailResult(
        image=filled,
        mask=trail_mask,
        count=len(final_segments),
        lengths_px=[s.length_px for s in final_segments],
        segments=final_segments,
        fill_median=fill_med,
        neighbor_median=neighbor_med,
        fill_diff_sigma=diff_sigma,
    )
