"""External-evaluator-compatible pixel and class-matched lesion metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import torch
from torch import Tensor

from wbbs_lguq.postprocess.regions import connected_components_2d


MetricValue = float | None


@dataclass(frozen=True)
class BinaryPixelMetrics:
    """Per-case binary metrics with the external evaluator's empty-case policy."""

    dice: MetricValue
    sensitivity: MetricValue
    specificity: MetricValue

    def to_dict(self) -> dict[str, MetricValue]:
        return asdict(self)


@dataclass(frozen=True)
class LesionwiseCounts:
    true_positive: int
    false_positive: int
    false_negative: int

    def __post_init__(self) -> None:
        if min(self.true_positive, self.false_positive, self.false_negative) < 0:
            raise ValueError("Lesion counts must be non-negative.")


def _safe_div(numerator: int, denominator: int) -> MetricValue:
    return None if denominator == 0 else numerator / denominator


def external_style_binary_pixel_metrics(ground_truth: Tensor, prediction: Tensor) -> BinaryPixelMetrics:
    """Match the multitask evaluator's per-case binary pixel metrics exactly."""
    if ground_truth.ndim != 2 or tuple(ground_truth.shape) != tuple(prediction.shape):
        raise ValueError("ground_truth and prediction must be matching 2D masks.")
    target = ground_truth.detach().to(device="cpu", dtype=torch.bool)
    pred = prediction.detach().to(device="cpu", dtype=torch.bool)
    tp = int((target & pred).sum().item())
    fp = int((~target & pred).sum().item())
    fn = int((target & ~pred).sum().item())
    tn = int((~target & ~pred).sum().item())
    return BinaryPixelMetrics(
        dice=_safe_div(2 * tp, 2 * tp + fp + fn),
        sensitivity=_safe_div(tp, tp + fn),
        specificity=_safe_div(tn, tn + fp),
    )


def mean_metric(values: Iterable[MetricValue]) -> MetricValue:
    present = [value for value in values if value is not None]
    return None if not present else sum(present) / len(present)


def mean_binary_pixel_metrics(metrics: Sequence[BinaryPixelMetrics]) -> BinaryPixelMetrics:
    if not metrics:
        raise ValueError("At least one metric value is required.")
    return BinaryPixelMetrics(
        dice=mean_metric(metric.dice for metric in metrics),
        sensitivity=mean_metric(metric.sensitivity for metric in metrics),
        specificity=mean_metric(metric.specificity for metric in metrics),
    )


def class_matched_lesion_counts(
    ground_truth: Tensor,
    prediction: Tensor,
    *,
    min_overlap_pixels: int = 1,
    connectivity: int = 8,
) -> LesionwiseCounts:
    """Greedily one-to-one match connected lesions, as in the external evaluator."""
    if min_overlap_pixels <= 0:
        raise ValueError("min_overlap_pixels must be positive.")
    if ground_truth.ndim != 2 or tuple(ground_truth.shape) != tuple(prediction.shape):
        raise ValueError("ground_truth and prediction must be matching 2D masks.")
    targets = connected_components_2d(ground_truth, connectivity=connectivity)
    predictions = connected_components_2d(prediction, connectivity=connectivity)
    matched_prediction_ids: set[int] = set()
    true_positive = 0
    for target in targets:
        best_prediction_id: int | None = None
        best_overlap = 0
        for candidate in predictions:
            if candidate.region_id in matched_prediction_ids:
                continue
            overlap = int((target.mask & candidate.mask).sum().item())
            if overlap > best_overlap:
                best_overlap = overlap
                best_prediction_id = candidate.region_id
        if best_prediction_id is not None and best_overlap >= min_overlap_pixels:
            true_positive += 1
            matched_prediction_ids.add(best_prediction_id)
    return LesionwiseCounts(
        true_positive=true_positive,
        false_positive=len(predictions) - len(matched_prediction_ids),
        false_negative=len(targets) - true_positive,
    )


def summarize_class_matched_lesions(
    counts: Sequence[LesionwiseCounts],
    *,
    case_count: int,
) -> dict[str, MetricValue | int | dict[str, MetricValue | str]]:
    """Produce the class-matched F1 and hard-segmentation FROC operating point."""
    if case_count <= 0:
        raise ValueError("case_count must be positive.")
    true_positive = sum(value.true_positive for value in counts)
    false_positive = sum(value.false_positive for value in counts)
    false_negative = sum(value.false_negative for value in counts)
    precision = _safe_div(true_positive, true_positive + false_positive)
    sensitivity = _safe_div(true_positive, true_positive + false_negative)
    f1 = _safe_div(2 * true_positive, 2 * true_positive + false_positive + false_negative)
    return {
        "tp_lesions": true_positive,
        "fp_lesions": false_positive,
        "fn_lesions": false_negative,
        "lesionwise_precision": precision,
        "lesionwise_sensitivity": sensitivity,
        "lesionwise_f1": f1,
        "froc": {
            "threshold_type": "hard_segmentation",
            "lesion_localization_fraction": sensitivity,
            "false_positives_per_case": false_positive / case_count,
        },
    }
