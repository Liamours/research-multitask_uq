from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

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
) -> FilteringResult:
    if len(regions) != len(region_scores):
        raise ValueError("regions and region_scores must have the same length.")
    if not regions:
        raise ValueError("At least one region is required.")
    filtered_mask = torch.zeros_like(regions[0].mask, dtype=torch.bool)
    kept_region_ids: List[int] = []
    removed_region_ids: List[int] = []
    for region, score in zip(regions, region_scores):
        value = score.normalized_score if use_normalized_scores else score.score
        if value is None:
            raise ValueError("Requested normalized filtering, but normalized scores are missing.")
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
