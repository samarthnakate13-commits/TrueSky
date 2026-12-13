"""
Plain-language template explanation generator for TrueSky (Phase 3).

Generates beginner-friendly explanation cards purely from deterministic
template sentences filled with measured numbers from the pipeline and Truth Check.
No LLM is ever used. Every sentence stays under 25 words.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from truesky.backend.pipeline.runner import CleaningPipelineResult
from truesky.backend.truthcheck.runner import TruthCheckResult


@dataclass
class ExplanationCard:
    """Structured explanation card with matching change-map color and icon."""

    id: str
    title: str
    color: str            # "blue", "yellow", "magenta", "green", "gold", "red", "orange"
    icon: str             # Lucide icon name
    sentences: list[str]
    details: list[str] = field(default_factory=list)


def _plural(n: int, singular: str, plural: str | None = None) -> str:
    """Return singular or plural noun form for count n."""
    if n == 1:
        return singular
    return plural if plural is not None else f"{singular}s"


def build_explanations(
    cleaning: CleaningPipelineResult,
    truth: TruthCheckResult,
) -> list[ExplanationCard]:
    """
    Build deterministic plain-language explanation cards from measured metrics.
    """
    cards: list[ExplanationCard] = []

    # 0. Calibration card (Purple)
    cal = cleaning.calibration
    if cal.applied:
        vig = round(cal.vignetting_pct or 0.0)
        cal_details = [
            cal.status_label,
            cal.notes,
            f"Dark exposure {cal.dark_exptime_s}s vs light {cal.light_exptime_s}s | Flat range: {cal.flat_min}..{cal.flat_max}",
            f"Hot pixels before vs after calibration: {cal.hot_pixels_before_cal} -> {cal.hot_pixels_after_cal} | Clipped < 0: {cal.clipped_below_zero_pct}%",
        ]
        if truth.calibration_audit is not None:
            ca = truth.calibration_audit
            cal_details.append(
                f"Calibration audit (raw -> cal): kept {ca.kept_count}, rem {ca.removed_count}, inv {ca.invented_count}, median flux change {ca.median_flux_change_pct:.2f}%"
            )
            cal_details.append(f"Hot pixels removed — not stars: {ca.excused_hot_pixels_count}")
            if ca.brightness_changed_count > 0:
                cal_details.append(
                    f"Calibration brightness-changed stars in >20% flat zone: {ca.brightness_changed_in_flat_gt20_count}/{ca.brightness_changed_count}"
                )
        cards.append(
            ExplanationCard(
                id="calibration",
                title="Sensor & lens calibration",
                color="purple",
                icon="sliders",
                sentences=[
                    f"We corrected your camera's dark noise and uneven lens brightness using the calibration frames ({vig}% darker corners fixed).",
                ],
                details=cal_details,
            )
        )
    else:
        cards.append(
            ExplanationCard(
                id="calibration",
                title="Sensor & lens calibration",
                color="purple",
                icon="sliders",
                sentences=[
                    "Camera calibration frames were not applied for this photo.",
                ],
                details=[cal.status_label],
            )
        )

    # 1. Background glow card (Blue)
    side = cleaning.background.brightest_side
    pct_bright = round(cleaning.background.brightest_pct)
    if cleaning.background.unevenness_before < 0.05 or pct_bright < 1:
        bg_sentences = [
            "Your sky was already even — we only levelled a tiny amount of glow.",
            "We kept a dark sky floor so faint stars are never clipped.",
        ]
    else:
        bg_sentences = [
            f"The {side} of your photo was {pct_bright}% brighter than the rest — this glow usually comes from city lights or the Moon.",
            "We removed that smooth sky glow while keeping a dark sky floor so faint stars are never clipped.",
        ]
    if cleaning.background.method == "classic_fallback":
        bg_sentences.append("GraXpert AI was unavailable, so we fell back to the classic sky model.")
    cards.append(
        ExplanationCard(
            id="background",
            title="Sky glow removed",
            color="blue",
            icon="sun",
            sentences=bg_sentences,
            details=[cleaning.background.method_label],
        )
    )

    # 2. Satellite trails card (Yellow)
    n_trails = cleaning.trails.count
    under_trail = truth.audit.under_trail_count
    if n_trails > 0:
        trail_word = _plural(n_trails, "satellite trail")
        trail_sentences = [
            f"We found {n_trails} {trail_word} crossing your photo.",
            "We filled the trail with noise matched to the surrounding sky.",
            "Yellow areas are estimates, not real data.",
        ]
        if under_trail > 0:
            star_word = _plural(under_trail, "star")
            trail_sentences.append(
                f"{under_trail} {star_word} sat under a satellite trail — we cannot verify those stars."
            )
    else:
        trail_sentences = [
            "No satellite or airplane trails were found crossing your photo.",
        ]
    cards.append(
        ExplanationCard(
            id="trails",
            title="Satellite trails",
            color="yellow",
            icon="minus",
            sentences=trail_sentences,
            details=[
                f"Under satellite trail — cannot verify: {under_trail}"
            ] if under_trail > 0 else [],
        )
    )

    # 3. Hot pixels card (Magenta)
    n_hp = cleaning.hot_pixels.count
    excused_hp = truth.audit.excused_hot_pixels_count
    dark_hp = getattr(cleaning.hot_pixels, "dark_hot_count", 0)
    hp_details: list[str] = []
    if excused_hp > 0:
        hp_details.append(f"Hot pixels fixed — not stars: {excused_hp}")
    if dark_hp > 0:
        hp_details.append(f"Master_Dark >5σ pixels also healed pre-debayer: {dark_hp}")
    if n_hp > 0:
        hp_word = _plural(n_hp, "hot pixel")
        hp_sentences = [
            f"We fixed {n_hp} {hp_word} before debayering — tiny single-pixel dots caused when a sensor warms up.",
        ]
        if excused_hp > 0:
            hp_sentences.append(
                f"{excused_hp} single-pixel dots appeared in the initial star scan; they are reported as fixed hot pixels, not lost stars."
            )
    else:
        hp_sentences = [
            "No isolated single-pixel hot pixels needed fixing in your photo.",
        ]
    cards.append(
        ExplanationCard(
            id="hot_pixels",
            title="Hot pixels fixed",
            color="magenta",
            icon="crosshair",
            sentences=hp_sentences,
            details=hp_details,
        )
    )

    # 4. Noise reduction card (Green)
    noise_pct = round(cleaning.denoise.noise_reduction_pct)
    flux_pct = truth.audit.median_flux_change_pct
    if cleaning.loaded.is_8bit:
        noise_sentences = [
            "Grain change can't be measured reliably on 8-bit images.",
            f"Star brightness changed by a median of {flux_pct:.1f}% across {truth.audit.kept_count} matched stars.",
        ]
    else:
        noise_sentences = [
            f"We reduced the background sky grain by {noise_pct}%.",
            f"Star brightness changed by a median of {flux_pct:.1f}% across {truth.audit.kept_count} matched stars.",
        ]
    cards.append(
        ExplanationCard(
            id="noise",
            title="Sky grain smoothed",
            color="green",
            icon="waves",
            sentences=noise_sentences,
        )
    )

    # 5. Truth Check summary card (Gold)
    aud = truth.audit
    inv_word = _plural(aud.invented_count, "new star")
    inv_verb = "was" if aud.invented_count == 1 else "were"
    rem_word = _plural(aud.removed_count, "real star")
    rem_verb = "was" if aud.removed_count == 1 else "were"
    truth_sentences = [
        f"We found {aud.before_total} stars before cleaning and {aud.after_total} after.",
        f"{aud.invented_count} {inv_word} {inv_verb} added and {aud.removed_count} {rem_word} {rem_verb} lost.",
    ]
    if aud.brightness_changed_count > 0:
        truth_sentences.append(
            f"{aud.brightness_changed_count} matched {_plural(aud.brightness_changed_count, 'star')} changed brightness by more than 50%."
        )
    if truth.residual.removed_star_count > 0:
        r_count = truth.residual.removed_star_count
        truth_sentences.append(
            f"Warning: {r_count} star-shaped {_plural(r_count, 'source')} appeared in the removed layer."
        )
    elif truth.residual.extended_signal_count > 0:
        r0 = truth.residual.extended_signal_regions[0]
        truth_sentences.append(
            f"Extended area at ({r0.x:.0f}, {r0.y:.0f}), {r0.area_px} px² — faint nebula or galaxy glow may have been reduced here."
        )
    else:
        truth_sentences.append(
            "Nothing star-shaped appeared in what we removed — only sky glow and random grain."
        )

    cards.append(
        ExplanationCard(
            id="truth",
            title="Truth Check verdict",
            color="gold",
            icon="shield-check",
            sentences=truth_sentences,
            details=[
                f"Truth Score: {truth.score.score:.1f} ({truth.score.label})",
                f"Under satellite trail — cannot verify: {aud.under_trail_count}",
                f"Hot pixels fixed — not stars: {aud.excused_hot_pixels_count}",
            ],
        )
    )

    # 6. Flagged coordinates card (only when something needs user inspection)
    flagged_details: list[str] = []
    for star in aud.removed_stars[:5]:
        flagged_details.append(f"Removed star at ({star.x:.0f}, {star.y:.0f}) px (red circle)")
    for star in aud.invented_stars[:5]:
        flagged_details.append(f"Invented star at ({star.x:.0f}, {star.y:.0f}) px (red X)")
    for star in aud.changed_stars[:5]:
        flagged_details.append(
            f"Brightness shifted ({star.flux_ratio:.2f}x) at ({star.x:.0f}, {star.y:.0f}) px (orange circle)"
        )
    for src in truth.residual.removed_sources[:5]:
        flagged_details.append(
            f"Removed signal at ({src.x:.0f}, {src.y:.0f}) px (What We Removed)"
        )
    for reg in truth.residual.extended_signal_regions[:5]:
        flagged_details.append(
            f"Extended region at ({reg.x:.0f}, {reg.y:.0f}) px, {reg.area_px} px² ({reg.peak_sigma:.1f}σ): faint nebula or galaxy glow may have been reduced here."
        )

    if flagged_details:
        total_flagged = (
            aud.removed_count
            + aud.invented_count
            + aud.brightness_changed_count
            + truth.residual.removed_star_count
            + truth.residual.extended_signal_count
        )
        flagged_sentences = [
            f"We flagged {total_flagged} {_plural(total_flagged, 'spot')} for you to inspect.",
        ]
        if truth.residual.extended_signal_regions:
            r0 = truth.residual.extended_signal_regions[0]
            flagged_sentences.append(
                f"Region near ({r0.x:.0f}, {r0.y:.0f}) px ({r0.area_px} px²): faint nebula or galaxy glow may have been reduced here."
            )
        else:
            flagged_sentences.append(
                "Check these coordinates in the Star Audit view above:"
            )
        cards.append(
            ExplanationCard(
                id="flagged",
                title="Where to double-check",
                color="orange",
                icon="alert-triangle",
                sentences=flagged_sentences,
                details=flagged_details,
            )
        )

    return cards
