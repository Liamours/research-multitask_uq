from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch import Tensor
import torch

from wbbs_lguq.postprocess.regions import connected_components_2d


@dataclass(frozen=True)
class DiceComparison:
    before: float
    after: float
    delta: float


@dataclass(frozen=True)
class BinarySegmentationMetrics:
    dice: float
    sensitivity: float
    specificity: float
    false_positive_regions: int


def dice_score(prediction: Tensor, target: Tensor, eps: float = 1e-8) -> float:
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape, got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    if eps <= 0:
        raise ValueError("eps must be positive.")
    pred = prediction.to(dtype=torch.bool)
    gt = target.to(dtype=torch.bool)
    intersection = torch.logical_and(pred, gt).sum().float()
    denominator = pred.sum().float() + gt.sum().float()
    if denominator.item() == 0:
        return 1.0
    return float(((2.0 * intersection) / denominator).item())


def compare_filtering_dice(
    prediction_before: Tensor,
    prediction_after: Tensor,
    target: Tensor,
) -> DiceComparison:
    before = dice_score(prediction_before, target)
    after = dice_score(prediction_after, target)
    return DiceComparison(before=before, after=after, delta=after - before)


def sensitivity_score(prediction: Tensor, target: Tensor) -> float:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    pred = prediction.to(dtype=torch.bool)
    gt = target.to(dtype=torch.bool)
    positives = gt.sum()
    if positives.item() == 0:
        return 1.0
    return float(torch.logical_and(pred, gt).sum().float().div(positives).item())


def specificity_score(prediction: Tensor, target: Tensor) -> float:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    pred = prediction.to(dtype=torch.bool)
    gt = target.to(dtype=torch.bool)
    negatives = torch.logical_not(gt).sum()
    if negatives.item() == 0:
        return 1.0
    true_negatives = torch.logical_and(torch.logical_not(pred), torch.logical_not(gt)).sum()
    return float(true_negatives.float().div(negatives).item())


def false_positive_regions(
    prediction: Tensor,
    target: Tensor,
    connectivity: int = 8,
) -> int:
    """Count predicted connected regions with no target-pixel overlap."""
    if prediction.ndim != 2 or tuple(prediction.shape) != tuple(target.shape):
        raise ValueError("prediction and target must be matching 2D masks.")
    target_mask = target.detach().to(device=prediction.device, dtype=torch.bool)
    regions = connected_components_2d(prediction, connectivity=connectivity)
    return sum(not bool(target_mask[region.mask].any().item()) for region in regions)


def binary_segmentation_metrics(
    prediction: Tensor,
    target: Tensor,
    connectivity: int = 8,
) -> BinarySegmentationMetrics:
    """Compute WBBS-relevant pixel metrics plus lesion-candidate false positives."""
    return BinarySegmentationMetrics(
        dice=dice_score(prediction, target),
        sensitivity=sensitivity_score(prediction, target),
        specificity=specificity_score(prediction, target),
        false_positive_regions=false_positive_regions(prediction, target, connectivity),
    )


# The functions below are additive. `BinarySegmentationMetrics` and
# `binary_segmentation_metrics` above are consumed by `lguq/workflow.py` and
# `evaluation/pguq_pixels.py`, so their shapes stay fixed; new metrics are separate
# callables that a reporting layer composes as it needs.


def iou_score(prediction: Tensor, target: Tensor) -> float:
    """Intersection over union (Jaccard).

    Follows :func:`dice_score`'s convention of returning 1.0 when both masks are
    empty, so the two overlap metrics agree on empty cases.
    """
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    pred = prediction.to(dtype=torch.bool)
    gt = target.to(dtype=torch.bool)
    union = torch.logical_or(pred, gt).sum().float()
    if union.item() == 0:
        return 1.0
    intersection = torch.logical_and(pred, gt).sum().float()
    return float((intersection / union).item())


def precision_score(prediction: Tensor, target: Tensor) -> float:
    """Positive predictive value. Returns 1.0 when nothing was predicted."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    pred = prediction.to(dtype=torch.bool)
    gt = target.to(dtype=torch.bool)
    predicted_positives = pred.sum()
    if predicted_positives.item() == 0:
        return 1.0
    return float(torch.logical_and(pred, gt).sum().float().div(predicted_positives).item())


def negative_predictive_value(prediction: Tensor, target: Tensor) -> float:
    """Share of predicted-negative pixels that are truly negative."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    pred = prediction.to(dtype=torch.bool)
    gt = target.to(dtype=torch.bool)
    predicted_negatives = torch.logical_not(pred).sum()
    if predicted_negatives.item() == 0:
        return 1.0
    true_negatives = torch.logical_and(torch.logical_not(pred), torch.logical_not(gt)).sum()
    return float(true_negatives.float().div(predicted_negatives).item())


def balanced_accuracy(prediction: Tensor, target: Tensor) -> float:
    """Mean of sensitivity and specificity.

    Reported because WBBS lesion masks are extremely class-imbalanced, so raw pixel
    accuracy is dominated by background and carries almost no information.
    """
    return 0.5 * (sensitivity_score(prediction, target) + specificity_score(prediction, target))


@dataclass(frozen=True)
class LesionDetectionCounts:
    """Region-level detection counts under a fixed overlap rule.

    A predicted region counts as a detection when it overlaps the target by at least
    ``min_overlap_pixels`` pixels; a target region counts as detected when at least one
    predicted region overlaps it by the same rule. Predicted and target regions are
    matched many-to-many rather than one-to-one, so a single predicted blob spanning two
    adjacent lesions detects both instead of being forced to pick one.
    """

    true_positive_regions: int
    false_positive_regions: int
    false_negative_regions: int
    predicted_regions: int
    target_regions: int

    @property
    def precision(self) -> float:
        if self.predicted_regions == 0:
            return 1.0
        return self.true_positive_regions / self.predicted_regions

    @property
    def recall(self) -> float:
        if self.target_regions == 0:
            return 1.0
        return (self.target_regions - self.false_negative_regions) / self.target_regions

    @property
    def f1(self) -> float:
        precision = self.precision
        recall = self.recall
        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)


def lesion_detection_counts(
    prediction: Tensor,
    target: Tensor,
    connectivity: int = 8,
    min_overlap_pixels: int = 1,
) -> LesionDetectionCounts:
    """Count region-level detections, misses, and false alarms.

    ``min_overlap_pixels=1`` means any single shared pixel counts as a detection, the
    most permissive rule and the one that matches how ``false_positive_regions`` above
    already decides. Raise it to require a more substantial hit; it is a reported
    parameter, not a universal constant.

    Labelling goes through ``scipy.ndimage.label`` and counts overlaps with ``bincount``
    rather than reusing ``connected_components_2d``. That helper materializes a full-size
    boolean mask per region and walks every pixel in Python, which costs seconds per
    1024x256 case and dominated a full-matrix sweep. The component decomposition is the
    same; only the bookkeeping differs. ``scipy`` is imported lazily so importing this
    module stays dependency-free for the pure-torch metrics above.
    """
    if prediction.ndim != 2 or tuple(prediction.shape) != tuple(target.shape):
        raise ValueError("prediction and target must be matching 2D masks.")
    if min_overlap_pixels < 1:
        raise ValueError("min_overlap_pixels must be at least 1.")
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")

    from scipy import ndimage

    predicted_array = prediction.detach().cpu().numpy().astype(bool)
    target_array = target.detach().cpu().numpy().astype(bool)
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)

    labelled_prediction, predicted_count = ndimage.label(predicted_array, structure=structure)
    labelled_target, target_count = ndimage.label(target_array, structure=structure)

    # bincount over the labels found under the other mask gives, per region, how many of
    # its pixels overlap. Index 0 is background and is discarded.
    prediction_overlap = np.bincount(
        labelled_prediction[target_array], minlength=predicted_count + 1
    )[1:]
    target_overlap = np.bincount(
        labelled_target[predicted_array], minlength=target_count + 1
    )[1:]

    true_positives = int((prediction_overlap >= min_overlap_pixels).sum())
    detected_targets = int((target_overlap >= min_overlap_pixels).sum())

    return LesionDetectionCounts(
        true_positive_regions=true_positives,
        false_positive_regions=predicted_count - true_positives,
        false_negative_regions=target_count - detected_targets,
        predicted_regions=int(predicted_count),
        target_regions=int(target_count),
    )
