"""Minimal region-filtering orchestration for local gradient UQ."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import torch
from torch import Tensor

from wbbs_lguq.common import RegionScore
from wbbs_lguq.metrics.segmentation import (
    BinarySegmentationMetrics,
    DiceComparison,
    binary_segmentation_metrics,
    compare_filtering_dice,
)
from wbbs_lguq.postprocess.filtering import FilteringResult, filter_regions_by_uncertainty
from wbbs_lguq.postprocess.regions import Region2D, connected_components_2d

from wbbs_lguq.lguq.scorer import LocalGradientsUQ


@dataclass(frozen=True)
class LGUQFilteringEvaluation:
    """Traceable result of scoring and filtering one lesion view/target."""

    target_name: str
    positive_class_index: int
    connectivity: int
    threshold: float
    reference_score_count: int
    regions: tuple[Region2D, ...]
    raw_scores: tuple[RegionScore, ...]
    normalized_scores: tuple[RegionScore, ...]
    filtering: FilteringResult
    dice: DiceComparison
    before_metrics: BinarySegmentationMetrics
    after_metrics: BinarySegmentationMetrics


def evaluate_lguq_filtering_with_reference_p95(
    scorer: LocalGradientsUQ,
    image: Tensor,
    prediction_mask: Tensor,
    ground_truth: Tensor,
    target_name: str,
    reference_p95: float,
    reference_score_count: int,
    threshold: float,
    connectivity: int = 8,
) -> LGUQFilteringEvaluation:
    """Apply a frozen validation P95 without retaining its raw score pool."""
    if not isfinite(reference_p95) or reference_p95 <= 0:
        raise ValueError("reference_p95 must be finite and positive.")
    if reference_score_count <= 0:
        raise ValueError("reference_score_count must be positive.")
    if prediction_mask.ndim != 2:
        raise ValueError(
            f"prediction_mask must have shape [H, W], got {tuple(prediction_mask.shape)}."
        )
    if ground_truth.ndim != 2 or tuple(ground_truth.shape) != tuple(prediction_mask.shape):
        raise ValueError("ground_truth must be a 2D mask matching prediction_mask.")

    prediction = prediction_mask.to(dtype=torch.bool)
    target = ground_truth.to(device=prediction.device, dtype=torch.bool)
    regions = tuple(connected_components_2d(prediction, connectivity=connectivity))
    raw_scores = tuple(
        scorer.score_regions_from_regions(image=image, regions=regions, target_name=target_name)
    )
    normalized_scores = tuple(
        RegionScore(
            region_id=score.region_id,
            area=score.area,
            bbox=score.bbox,
            target_name=score.target_name,
            score=score.score,
            normalized_score=score.score / reference_p95,
        )
        for score in raw_scores
    )
    filtering = filter_regions_by_uncertainty(
        regions=regions,
        region_scores=normalized_scores,
        threshold=threshold,
        prediction_mask=prediction,
    )
    return LGUQFilteringEvaluation(
        target_name=target_name,
        positive_class_index=scorer.positive_class_index,
        connectivity=connectivity,
        threshold=threshold,
        reference_score_count=reference_score_count,
        regions=regions,
        raw_scores=raw_scores,
        normalized_scores=normalized_scores,
        filtering=filtering,
        dice=compare_filtering_dice(prediction, filtering.filtered_mask, target),
        before_metrics=binary_segmentation_metrics(prediction, target, connectivity),
        after_metrics=binary_segmentation_metrics(filtering.filtered_mask, target, connectivity),
    )


def evaluate_lguq_filtering(
    scorer: LocalGradientsUQ,
    image: Tensor,
    prediction_mask: Tensor,
    ground_truth: Tensor,
    target_name: str,
    low_uncertainty_scores: Sequence[float],
    threshold: float,
    connectivity: int = 8,
) -> LGUQFilteringEvaluation:
    """Score, normalize, filter, and evaluate one 2D lesion prediction.

    ``prediction_mask`` must come from one adapter-selected lesion view and
    lesion target. Reference-pool construction and threshold selection are
    deliberately caller-owned experimental decisions.
    """
    if prediction_mask.ndim != 2:
        raise ValueError(
            f"prediction_mask must have shape [H, W], got {tuple(prediction_mask.shape)}."
        )
    if ground_truth.ndim != 2 or tuple(ground_truth.shape) != tuple(prediction_mask.shape):
        raise ValueError("ground_truth must be a 2D mask matching prediction_mask.")

    prediction = prediction_mask.to(dtype=torch.bool)
    target = ground_truth.to(device=prediction.device, dtype=torch.bool)
    regions = tuple(connected_components_2d(prediction, connectivity=connectivity))
    raw_scores = tuple(
        scorer.score_regions_from_regions(image=image, regions=regions, target_name=target_name)
    )
    normalized_scores = tuple(
        scorer.with_normalized_scores(raw_scores, low_uncertainty_scores)
    )
    filtering = filter_regions_by_uncertainty(
        regions=regions,
        region_scores=normalized_scores,
        threshold=threshold,
        prediction_mask=prediction,
    )
    return LGUQFilteringEvaluation(
        target_name=target_name,
        positive_class_index=scorer.positive_class_index,
        connectivity=connectivity,
        threshold=threshold,
        reference_score_count=len(low_uncertainty_scores),
        regions=regions,
        raw_scores=raw_scores,
        normalized_scores=normalized_scores,
        filtering=filtering,
        dice=compare_filtering_dice(prediction, filtering.filtered_mask, target),
        before_metrics=binary_segmentation_metrics(prediction, target, connectivity),
        after_metrics=binary_segmentation_metrics(filtering.filtered_mask, target, connectivity),
    )
