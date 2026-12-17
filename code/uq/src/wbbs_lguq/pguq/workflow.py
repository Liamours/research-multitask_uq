"""Complete-map pixel filtering for pixel-wise gradient UQ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Sequence

import torch
from torch import Tensor

from wbbs_lguq.common import normalize_scores
from wbbs_lguq.metrics.segmentation import (
    BinarySegmentationMetrics,
    DiceComparison,
    binary_segmentation_metrics,
    compare_filtering_dice,
)
from wbbs_lguq.pguq.scorer import PixelGradientsUQ, PixelScoreMap


@dataclass(frozen=True)
class PixelFilteringResult:
    """A thresholded complete pixel-wise gradient UQ map for one explicitly scored pixel mask."""

    scored_mask: Tensor
    normalized_scores: Tensor
    filtered_mask: Tensor
    threshold: float
    reference_score_count: int
    kept_pixel_count: int
    removed_pixel_count: int


@dataclass(frozen=True)
class PGUQPixelCalibration:
    """Frozen P95 normalizer for validation true-positive pixel scores."""

    reference_score_count: int
    reference_p95: float
    threshold: float = 1.0

    def __post_init__(self) -> None:
        if self.reference_score_count <= 0:
            raise ValueError("reference_score_count must be positive.")
        if not isfinite(self.reference_p95) or self.reference_p95 <= 0:
            raise ValueError("reference_p95 must be finite and positive.")
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and non-negative.")

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class PGUQPixelFilteringEvaluation:
    """Traceable before/after pixel refinement for one lesion prediction mask."""

    target_name: str
    positive_class_index: int
    pixel_scores: PixelScoreMap
    filtering: PixelFilteringResult
    dice: DiceComparison
    before_metrics: BinarySegmentationMetrics
    after_metrics: BinarySegmentationMetrics


def calibrate_pguq_pixel_scores(low_uncertainty_scores: Sequence[float]) -> PGUQPixelCalibration:
    """Freeze the P95 of validation true-positive predicted-pixel scores."""
    if not low_uncertainty_scores:
        raise ValueError("Validation true-positive pixel scores are required for pixel-wise gradient UQ calibration.")
    # Delegate score validation and percentile interpolation to the shared
    # normalization implementation.
    reference_p95 = 1.0 / normalize_scores([1.0], low_uncertainty_scores)[0]
    return PGUQPixelCalibration(
        reference_score_count=len(low_uncertainty_scores),
        reference_p95=reference_p95,
    )


def _validate_complete_pixel_map(pixel_scores: PixelScoreMap, scored_mask: Tensor) -> Tensor:
    pixel_scores.require_complete("pixel filtering")
    mask = scored_mask.detach().to(device=pixel_scores.scores.device, dtype=torch.bool)
    if mask.ndim != 2 or tuple(mask.shape) != tuple(pixel_scores.scores.shape):
        raise ValueError("scored_mask must match the 2D PixelScoreMap shape.")
    selected_count = int(mask.sum().item())
    if selected_count != pixel_scores.selected_pixel_count:
        raise ValueError(
            "scored_mask does not match PixelScoreMap coverage metadata; "
            "only the exact fully scored mask may be filtered."
        )
    return mask


def filter_complete_pguq_pixels_with_calibration(
    pixel_scores: PixelScoreMap,
    scored_mask: Tensor,
    calibration: PGUQPixelCalibration,
) -> PixelFilteringResult:
    """Apply a frozen validation P95 without retaining the full reference pool."""
    mask = _validate_complete_pixel_map(pixel_scores, scored_mask)
    normalized_scores = torch.zeros_like(pixel_scores.scores, dtype=torch.float32)
    if bool(mask.any().item()):
        normalized_scores[mask] = pixel_scores.scores[mask] / calibration.reference_p95
    filtered_mask = mask & (normalized_scores <= calibration.threshold)
    selected_count = int(mask.sum().item())
    kept_pixel_count = int(filtered_mask.sum().item())
    return PixelFilteringResult(
        scored_mask=mask,
        normalized_scores=normalized_scores,
        filtered_mask=filtered_mask,
        threshold=calibration.threshold,
        reference_score_count=calibration.reference_score_count,
        kept_pixel_count=kept_pixel_count,
        removed_pixel_count=selected_count - kept_pixel_count,
    )


def filter_complete_pguq_pixels(
    pixel_scores: PixelScoreMap,
    scored_mask: Tensor,
    low_uncertainty_scores: Sequence[float],
    threshold: float,
) -> PixelFilteringResult:
    """Keep low-UQ pixels from a complete score map only.

    ``scored_mask`` is deliberately explicit: it proves which pixels were
    fully scored and prevents background zeros or an incomplete map from being
    interpreted as valid pixel-wise gradient UQ values.
    """
    calibration = calibrate_pguq_pixel_scores(low_uncertainty_scores)
    return filter_complete_pguq_pixels_with_calibration(
        pixel_scores,
        scored_mask,
        PGUQPixelCalibration(
            reference_score_count=calibration.reference_score_count,
            reference_p95=calibration.reference_p95,
            threshold=threshold,
        ),
    )


def evaluate_pguq_pixel_filtering(
    scorer: PixelGradientsUQ,
    image: Tensor,
    prediction_mask: Tensor,
    ground_truth: Tensor,
    target_name: str,
    low_uncertainty_scores: Sequence[float],
    threshold: float,
    connectivity: int = 8,
) -> PGUQPixelFilteringEvaluation:
    """Score every candidate pixel, filter high-UQ pixels, and evaluate it.

    Supplying the original predicted lesion mask yields pixel-wise gradient UQ-only refinement.
    Supplying local gradient UQ's retained-region mask yields the combined local gradient UQ -> pixel-wise gradient UQ
    pipeline without allowing pixel-wise gradient UQ to restore a local gradient UQ-removed region.
    """
    prediction = prediction_mask.detach().to(dtype=torch.bool)
    target = ground_truth.detach().to(device=prediction.device, dtype=torch.bool)
    if prediction.ndim != 2 or target.ndim != 2 or tuple(prediction.shape) != tuple(target.shape):
        raise ValueError("prediction_mask and ground_truth must be matching 2D masks.")
    if bool(prediction.any().item()):
        pixel_scores = scorer.score_full_map(image, prediction, target_name)
    else:
        pixel_scores = PixelScoreMap(
            scores=torch.zeros_like(prediction, dtype=torch.float32),
            selected_pixel_count=0,
            scored_pixel_count=0,
            is_complete=True,
        )
    filtering = filter_complete_pguq_pixels(
        pixel_scores=pixel_scores,
        scored_mask=prediction,
        low_uncertainty_scores=low_uncertainty_scores,
        threshold=threshold,
    )
    return PGUQPixelFilteringEvaluation(
        target_name=target_name,
        positive_class_index=scorer.positive_class_index,
        pixel_scores=pixel_scores,
        filtering=filtering,
        dice=compare_filtering_dice(prediction, filtering.filtered_mask, target),
        before_metrics=binary_segmentation_metrics(prediction, target, connectivity),
        after_metrics=binary_segmentation_metrics(filtering.filtered_mask, target, connectivity),
    )
