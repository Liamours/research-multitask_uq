from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import List, Optional, Sequence

import torch
from torch import Tensor

from wbbs_lguq.common import RegionScore
from wbbs_lguq.postprocess.regions import Region2D


@dataclass(frozen=True)
class FilteringResult:
    filtered_mask: Tensor
    kept_region_ids: List[int]
    removed_region_ids: List[int]
    threshold: float


def filter_regions_by_uncertainty(
    regions: Sequence[Region2D],
    region_scores: Sequence[RegionScore],
    threshold: float,
    use_normalized_scores: bool = True,
    prediction_mask: Optional[Tensor] = None,
) -> FilteringResult:
    if not isfinite(threshold):
        raise ValueError("threshold must be finite.")
    if not regions:
        if len(region_scores) != 0:
            raise ValueError("region_scores must be empty when regions are empty.")
        if prediction_mask is None:
            raise ValueError("prediction_mask is required when filtering an empty region set.")
        return FilteringResult(
            filtered_mask=torch.zeros_like(prediction_mask, dtype=torch.bool),
            kept_region_ids=[],
            removed_region_ids=[],
            threshold=threshold,
        )
    region_ids = [region.region_id for region in regions]
    score_ids = [score.region_id for score in region_scores]
    if len(set(region_ids)) != len(region_ids) or len(set(score_ids)) != len(score_ids):
        raise ValueError("regions and region_scores must have unique region IDs.")
    if set(region_ids) != set(score_ids):
        raise ValueError("regions and region_scores must reference the same region IDs.")
    scores_by_id = {score.region_id: score for score in region_scores}
    filtered_mask = torch.zeros_like(regions[0].mask, dtype=torch.bool)
    kept_region_ids: List[int] = []
    removed_region_ids: List[int] = []
    for region in regions:
        if region.mask.shape != filtered_mask.shape or region.mask.device != filtered_mask.device:
            raise ValueError("All region masks must have the same shape and device.")
        score = scores_by_id[region.region_id]
        value = score.normalized_score if use_normalized_scores else score.score
        if value is None:
            raise ValueError("Requested normalized filtering, but normalized scores are missing.")
        value = float(value)
        if not isfinite(value):
            raise ValueError("Region uncertainty scores must be finite.")
        if value > threshold:
            removed_region_ids.append(region.region_id)
            continue
        filtered_mask |= region.mask
        kept_region_ids.append(region.region_id)
    return FilteringResult(
        filtered_mask=filtered_mask,
        kept_region_ids=kept_region_ids,
        removed_region_ids=removed_region_ids,
        threshold=threshold,
    )
