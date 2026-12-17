from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import List, Optional, Sequence

import torch


class NormalizationError(ValueError):
    """Raised when uncertainty normalization cannot be computed."""


@dataclass(frozen=True)
class RegionScore:
    region_id: int
    area: int
    bbox: tuple[int, int, int, int]
    target_name: str
    score: float
    normalized_score: Optional[float] = None


def normalize_scores(raw_scores: Sequence[float], low_uncertainty_scores: Sequence[float]) -> List[float]:
    """Normalize non-negative uncertainty scores by the low-uncertainty P95."""
    if len(low_uncertainty_scores) == 0:
        raise NormalizationError("Low-uncertainty reference scores are required for normalization.")
    values = [float(score) for score in raw_scores]
    reference_values = [float(score) for score in low_uncertainty_scores]
    if any(not isfinite(score) or score < 0.0 for score in values):
        raise NormalizationError("Raw uncertainty scores must be finite and non-negative.")
    if any(not isfinite(score) or score < 0.0 for score in reference_values):
        raise NormalizationError("Low-uncertainty reference scores must be finite and non-negative.")
    reference = torch.tensor(reference_values, dtype=torch.float64)
    percentile = torch.quantile(reference, 0.95).item()
    if not isfinite(percentile) or percentile <= 0:
        raise NormalizationError("Normalization percentile must be positive.")
    return [score / percentile for score in values]
