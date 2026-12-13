"""
PNG report and overlay card renderer for TrueSky.

Uses the bundled OFL-licensed DM Sans TTF font so all Unicode symbols (arrows,
em-dashes, multiplication/minus signs) render cleanly without missing glyphs.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from truesky.backend.pipeline.runner import CleaningPipelineResult
from truesky.backend.truthcheck.runner import TruthCheckResult
from truesky.backend.explain import ExplanationCard


FONT_PATH = Path(__file__).resolve().parent / "assets" / "fonts" / "DMSans.ttf"


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the bundled DM Sans TTF font at the requested point size."""
    if FONT_PATH.exists():
        return ImageFont.truetype(str(FONT_PATH), size=size)
    return ImageFont.load_default(size=size)


def add_legend_bar(
    img_u8: np.ndarray,
    items: list[tuple[tuple[int, int, int], str]],
) -> np.ndarray:
    """Append a clean dark legend bar with colored dots beneath an overlay image (never clipped)."""
    h, w = img_u8.shape[:2]
    padding_x = 24
    item_gap = 26
    dot_text_gap = 9
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def _measure_single_row(sz: int):
        f = get_font(sz)
        r_dot = max(6, int(round(sz * 0.42)))
        total_w = 2 * padding_x
        widths = []
        for idx, (_, lbl) in enumerate(items):
            bbox = probe.textbbox((0, 0), lbl, font=f)
            item_w = (2 * r_dot) + dot_text_gap + (bbox[2] - bbox[0])
            widths.append(item_w)
            total_w += item_w + (item_gap if idx < len(items) - 1 else 0)
        return f, r_dot, total_w, widths

    base_bar_h = max(56, int(round(h * 0.045)))
    font_sz = max(16, int(round(base_bar_h * 0.34)))
    font, r, total_w, widths = _measure_single_row(font_sz)
    while total_w > w and font_sz > 15:
        font_sz -= 1
        font, r, total_w, widths = _measure_single_row(font_sz)

    # Wrap into rows if width is still narrower than 1 row (e.g. narrow crops)
    rows: list[list[tuple[tuple[int, int, int], str, int]]] = [[]]
    cur_x = padding_x
    for (color, lbl), item_w in zip(items, widths):
        if rows[-1] and cur_x + item_w + padding_x > w:
            rows.append([])
            cur_x = padding_x
        rows[-1].append((color, lbl, item_w))
        cur_x += item_w + item_gap

    row_h = max(44, int(round(font_sz * 2.1)))
    bar_h = 8 + len(rows) * row_h
    bar = np.full((bar_h, w, 3), 18, dtype=np.uint8)
    bar[:2, :, :] = 42

    pil_bar = Image.fromarray(bar)
    draw = ImageDraw.Draw(pil_bar)
    for row_idx, row_items in enumerate(rows):
        x_cursor = padding_x
        cy = 6 + row_idx * row_h + row_h // 2
        for color, label, _ in row_items:
            draw.ellipse([x_cursor, cy - r, x_cursor + 2 * r, cy + r], fill=color)
            x_cursor += 2 * r + dot_text_gap
            bbox = draw.textbbox((0, 0), label, font=font)
            text_h = bbox[3] - bbox[1]
            draw.text((x_cursor, cy - text_h // 2 - bbox[1]), label, fill=(243, 238, 227), font=font)
            x_cursor += (bbox[2] - bbox[0]) + item_gap

    return np.vstack([img_u8, np.asarray(pil_bar, dtype=np.uint8)])


def render_before_after_side_by_side(before_u8: np.ndarray, after_u8: np.ndarray) -> np.ndarray:
    """Place stretched before and after images side by side with clear labels."""
    h, w = before_u8.shape[:2]
    div = np.full((h, 8, 3), 42, dtype=np.uint8)
    sbs = np.hstack([before_u8, div, after_u8])
    pil_sbs = Image.fromarray(sbs)
    draw = ImageDraw.Draw(pil_sbs)
    font = get_font(max(24, int(round(h * 0.018))))

    draw.rounded_rectangle([20, 20, 180, 74], radius=10, fill=(13, 11, 34))
    draw.text((38, 30), "Before", fill=(243, 238, 227), font=font)

    draw.rounded_rectangle([w + 28, 20, w + 170, 74], radius=10, fill=(13, 11, 34))
    draw.text((w + 46, 30), "After", fill=(245, 197, 24), font=font)
    return np.asarray(pil_sbs, dtype=np.uint8)


def render_truth_score_card(
    title_name: str,
    filename: str,
    cleaning: CleaningPipelineResult,
    truth: TruthCheckResult,
) -> np.ndarray:
    """Render a standalone high-contrast Truth Score summary card PNG showing Stage 1 & Stage 2."""
    card = Image.new("RGB", (1240, 610), (13, 11, 34))
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle([24, 24, 1216, 586], radius=18, fill=(23, 20, 46), outline=(42, 37, 80), width=2)

    f_title = get_font(28)
    f_big = get_font(74)
    f_sub = get_font(20)
    f_small = get_font(17)

    draw.text((56, 46), f"TrueSky Truth Score — {title_name}", fill=(243, 238, 227), font=f_title)
    draw.text(
        (56, 86),
        f"File: {filename} ({cleaning.loaded.width}×{cleaning.loaded.height}, {cleaning.loaded.file_format})",
        fill=(185, 180, 214),
        font=f_small,
    )

    score_val = truth.score.score
    score_col = (245, 197, 24) if score_val >= 98 else ((245, 158, 11) if score_val >= 90 else (239, 68, 68))
    draw.text((56, 122), f"{score_val:.1f}", fill=score_col, font=f_big)
    draw.text((240, 144), truth.score.label, fill=(243, 238, 227), font=f_title)
    draw.text((240, 184), f"Stage 2 Formula: {truth.score.formula_text}", fill=(185, 180, 214), font=f_small)

    cal = cleaning.calibration
    ca = truth.calibration_audit
    if cal.applied and ca is not None:
        stage1_line = (
            f"Stage 1 (Calibration raw → cal): kept {ca.kept_count}, rem {ca.removed_count}, inv {ca.invented_count}, "
            f"hot px not stars {ca.excused_hot_pixels_count}, flux chg {ca.median_flux_change_pct:.2f}%"
        )
    else:
        stage1_line = f"Stage 1 (Calibration): {cal.status_label}"

    if cleaning.loaded.is_8bit:
        noise_line = f"Grain: 8-bit source (noise metric skipped)   |   Time: {cleaning.elapsed_seconds:.2f}s"
    else:
        noise_line = (
            f"Noise sigma: {cleaning.denoise.sigma_before:.6f} → {cleaning.denoise.sigma_after:.6f} "
            f"(-{cleaning.denoise.noise_reduction_pct:.1f}%)   |   Time: {cleaning.elapsed_seconds:.2f}s"
        )

    lines = [
        stage1_line,
        f"Stage 2 (Truth Check pre-clean → final): {truth.audit.before_total} → {truth.audit.after_total} stars",
        f"Kept: {truth.audit.kept_count}   |   Removed: {truth.audit.removed_count}   |   Invented: {truth.audit.invented_count}",
        f"Brightness changed (>50%): {truth.audit.brightness_changed_count}   |   Median flux change: {truth.audit.median_flux_change_pct:.2f}%",
        f"Under satellite trail (cannot verify): {truth.audit.under_trail_count}   |   Hot pixels fixed (not stars): {truth.audit.excused_hot_pixels_count}",
        f"Trails filled: {cleaning.trails.count}   |   Hot pixels fixed: {cleaning.hot_pixels.count}   |   Stars in removed part: {truth.residual.removed_star_count}",
        f"Background unevenness: {cleaning.background.unevenness_before:.4f} → {cleaning.background.unevenness_after:.4f} ({cleaning.background.method_label})",
        f"Sky floors RGB: {cleaning.background.channel_floors_before} → {cleaning.background.channel_floors_after}",
        noise_line,
    ]
    y = 236
    for ln in lines:
        draw.text((56, y), ln, fill=(243, 238, 227), font=f_sub)
        y += 35

    return np.asarray(card, dtype=np.uint8)


def render_combined_report(
    title_name: str,
    filename: str,
    cleaning: CleaningPipelineResult,
    truth: TruthCheckResult,
    cards: list[ExplanationCard],
) -> np.ndarray:
    """Build one combined shareable PNG report containing score card, panels, and explanations."""
    score_card = render_truth_score_card(title_name, filename, cleaning, truth)
    w_target = 1240

    def fit_panel(img_u8: np.ndarray, label: str) -> np.ndarray:
        pw = 600
        ph = int(round(img_u8.shape[0] * (pw / img_u8.shape[1])))
        resized = cv2.resize(img_u8, (pw, ph), interpolation=cv2.INTER_AREA)
        pil_p = Image.fromarray(resized)
        d = ImageDraw.Draw(pil_p)
        d.rounded_rectangle([12, 12, 220, 48], radius=8, fill=(13, 11, 34))
        d.text((22, 18), label, fill=(243, 238, 227), font=get_font(18))
        return np.asarray(pil_p, dtype=np.uint8)

    p_before = fit_panel(cleaning.before_stretched, "Before")
    p_after = fit_panel(cleaning.after_stretched, "After (Cleaned)")
    p_cm = fit_panel(truth.changemap_u8, "Change Map")
    p_sa = fit_panel(truth.staraudit_u8, "Star Audit")

    pad_col = np.full((p_before.shape[0], 16, 3), 13, dtype=np.uint8)
    row1 = np.hstack([np.full((p_before.shape[0], 12, 3), 13, dtype=np.uint8), p_before, pad_col, p_after, np.full((p_before.shape[0], 12, 3), 13, dtype=np.uint8)])
    row2 = np.hstack([np.full((p_cm.shape[0], 12, 3), 13, dtype=np.uint8), p_cm, pad_col, p_sa, np.full((p_cm.shape[0], 12, 3), 13, dtype=np.uint8)])

    # Render explanations block with proper word wrapping (never truncate)
    f_h = get_font(20)
    f_b = get_font(16)
    max_text_w = w_target - 96
    probe_img = Image.new("RGB", (10, 10))
    probe_draw = ImageDraw.Draw(probe_img)

    def _wrap_text(text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        lines: list[str] = [words[0]]
        for word in words[1:]:
            candidate = f"{lines[-1]} {word}"
            bbox = probe_draw.textbbox((0, 0), candidate, font=f_b)
            if (bbox[2] - bbox[0]) <= max_text_w:
                lines[-1] = candidate
            else:
                lines.append(word)
        return lines

    wrapped_blocks: list[tuple[str, list[str]]] = []
    total_body_lines = 0
    for c in cards:
        lines = _wrap_text(" ".join(c.sentences))
        if c.id == "flagged" and c.details:
            for d in c.details:
                lines.extend(_wrap_text(f"- {d}"))
        wrapped_blocks.append((c.title, lines))
        total_body_lines += max(1, len(lines))

    exp_h = 44 + len(wrapped_blocks) * 38 + total_body_lines * 23
    exp_img = Image.new("RGB", (w_target, exp_h), (13, 11, 34))
    ed = ImageDraw.Draw(exp_img)
    ed.rounded_rectangle([24, 12, w_target - 24, exp_h - 16], radius=16, fill=(23, 20, 46), outline=(42, 37, 80), width=2)
    ey = 28
    for title, lines in wrapped_blocks:
        ed.text((48, ey), title, fill=(245, 197, 24), font=f_h)
        ey += 26
        for ln in lines:
            ed.text((48, ey), ln, fill=(243, 238, 227), font=f_b)
            ey += 23
        ey += 12

    spacer = np.full((16, w_target, 3), 13, dtype=np.uint8)
    return np.vstack([score_card, spacer, row1, spacer, row2, np.asarray(exp_img, dtype=np.uint8)])
