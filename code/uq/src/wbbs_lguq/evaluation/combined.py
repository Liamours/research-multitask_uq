"""Composition of local gradient UQ region filtering followed by pixel-wise gradient UQ pixel refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from torch import Tensor

from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.lguq.workflow import LGUQFilteringEvaluation, evaluate_lguq_filtering
from wbbs_lguq.pguq.scorer import PixelGradientsUQ
from wbbs_lguq.pguq.workflow import PGUQPixelFilteringEvaluation, evaluate_pguq_pixel_filtering


@dataclass(frozen=True)
class CombinedUQFilteringEvaluation:
    """Baseline -> local gradient UQ region gate -> pixel-wise gradient UQ pixel refinement result."""

    lguq: LGUQFilteringEvaluation
    pguq: PGUQPixelFilteringEvaluation


def evaluate_lguq_then_pguq_filtering(
    *,
    lguq_scorer: LocalGradientsUQ,
    pguq_scorer: PixelGradientsUQ,
    image: Tensor,
    prediction_mask: Tensor,
    ground_truth: Tensor,
    lguq_target_name: str,
    pguq_target_name: str,
    lguq_low_uncertainty_scores: Sequence[float],
    pguq_low_uncertainty_scores: Sequence[float],
    lguq_threshold: float,
    pguq_threshold: float,
    connectivity: int = 8,
) -> CombinedUQFilteringEvaluation:
    """Filter high-UQ regions first, then high-UQ pixels inside retained regions."""
    if lguq_scorer.positive_class_index != pguq_scorer.positive_class_index:
        raise ValueError("Local gradient UQ and pixel-wise gradient UQ scorers must use the same selected lesion class.")
    lguq = evaluate_lguq_filtering(
        scorer=lguq_scorer,
        image=image,
        prediction_mask=prediction_mask,
        ground_truth=ground_truth,
        target_name=lguq_target_name,
        low_uncertainty_scores=lguq_low_uncertainty_scores,
        threshold=lguq_threshold,
        connectivity=connectivity,
    )
    pguq = evaluate_pguq_pixel_filtering(
        scorer=pguq_scorer,
        image=image,
        prediction_mask=lguq.filtering.filtered_mask,
        ground_truth=ground_truth,
        target_name=pguq_target_name,
        low_uncertainty_scores=pguq_low_uncertainty_scores,
        threshold=pguq_threshold,
        connectivity=connectivity,
    )
    return CombinedUQFilteringEvaluation(lguq=lguq, pguq=pguq)
