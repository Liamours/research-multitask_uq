from __future__ import annotations

from dataclasses import dataclass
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
    if not low_uncertainty_scores:
        raise NormalizationError("Low-uncertainty reference scores are required for normalization.")
    reference = torch.tensor(low_uncertainty_scores, dtype=torch.float32)
    percentile = torch.quantile(reference, 0.95).item()
    if percentile <= 0:
        raise NormalizationError("Normalization percentile must be positive.")
    return [score / percentile for score in raw_scores]
