"""
Truth Score calculator for TrueSky.

Computes the transparent verification score from measured star audit counts
and residual source detections:
    score = 100 * kept / (kept + removed + invented) - 5 * removed_residual_sources
clamped to [0, 100].
"""

from __future__ import annotations

from dataclasses import dataclass

from .audit import StarAuditResult
from .residual import ResidualResult


@dataclass
class TruthScoreResult:
    """Computed Truth Score, human label, and exact formula breakdown."""

    score: float
    label: str
    base_score: float
    residual_penalty: float
    formula_text: str


def compute_truth_score(audit: StarAuditResult, residual: ResidualResult) -> TruthScoreResult:
    """Compute the Truth Score and status label from audit and residual results."""
    denom = audit.kept_count + audit.removed_count + audit.invented_count
    if denom == 0:
        base_score = 0.0
    else:
        base_score = 100.0 * float(audit.kept_count) / float(denom)

    penalty = 5.0 * float(residual.removed_star_count)
    score = max(0.0, min(100.0, base_score - penalty))
    score_rounded = round(score, 1)

    if score_rounded < 90.0:
        label = "Warning"
    elif residual.extended_signal_count > 0:
        label = "Check flagged areas"
    elif score_rounded >= 98.0:
        label = "Verified"
    else:
        label = "Minor changes, check flagged stars"

    formula_text = (
        f"100 × {audit.kept_count} / ({audit.kept_count} + {audit.removed_count} + {audit.invented_count})"
        f" − 5 × {residual.removed_star_count} = {score_rounded:.1f}"
    )

    return TruthScoreResult(
        score=score_rounded,
        label=label,
        base_score=round(base_score, 1),
        residual_penalty=round(penalty, 1),
        formula_text=formula_text,
    )
