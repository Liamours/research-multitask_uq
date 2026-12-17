"""Per-region scores and features for every non-gradient UQ method in the comparison.

One model forward supplies all of these, which matters because the GPU is shared
across lanes. Scores that need a fitted statistic (standardized max logits,
Mahalanobis distance, MetaSeg meta-classification) emit their raw per-region
inputs here and are calibrated later on the validation split.

Score direction is uniform: larger means more uncertain, so every score can go
through the same P95 normalization and ``<= 1.0`` filtering rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wbbs_lguq.evaluation.labeling import label_components

# Rottmann et al. (arXiv:1811.00648) aggregate dispersion measures over each
# predicted segment, separating interior from boundary pixels, and add geometry.
METASEG_FEATURE_NAMES = (
    "area",
    "log_area",
    "boundary_fraction",
    "mean_entropy",
    "mean_entropy_interior",
    "mean_entropy_boundary",
    "mean_margin",
    "mean_variation_ratio",
    "max_entropy",
    "min_margin",
    "std_entropy",
    "mean_positive_probability",
    "bbox_fill_fraction",
    "relative_row",
)


@dataclass
class RegionObservation:
    """Everything recorded for one predicted connected region."""

    region_id: int
    area: int
    ground_truth_overlap_pixels: int
    scores: dict[str, float] = field(default_factory=dict)
    metaseg_features: list[float] = field(default_factory=list)
    mean_feature: list[float] = field(default_factory=list)
    mean_max_logit: float = 0.0
    predicted_class: int = 0


def normalized_entropy(probabilities: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy over the class axis, divided by ``log(C)``."""
    if probabilities.shape[0] < 2:
        raise ValueError("Entropy needs at least two classes.")
    clipped = np.clip(probabilities, eps, None)
    entropy = -(clipped * np.log(clipped)).sum(axis=0)
    return entropy / float(np.log(probabilities.shape[0]))


def probability_margin(probabilities: np.ndarray) -> np.ndarray:
    """Difference between the top two class probabilities, per pixel."""
    if probabilities.shape[0] < 2:
        raise ValueError("Margin needs at least two classes.")
    ordered = np.sort(probabilities, axis=0)
    return ordered[-1] - ordered[-2]


def _interior_mask(selector: np.ndarray) -> np.ndarray:
    """Pixels of ``selector`` whose four neighbours are all inside it."""
    padded = np.pad(selector, 1, mode="constant", constant_values=False)
    return (
        selector
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )


def describe_regions(
    *,
    probabilities: np.ndarray,
    logits: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    positive_class_index: int,
    features: np.ndarray | None = None,
    connectivity: int = 8,
) -> tuple[list[RegionObservation], list[int], list[tuple[int, int, int]]]:
    """Describe every predicted region, plus the ground-truth overlap matrix.

    ``probabilities`` and ``logits`` are ``[C, H, W]``. ``features``, when given,
    is ``[F, h, w]`` from a decoder layer and is average-pooled per region after
    nearest-neighbour upsampling to the prediction grid; that mean vector is the
    input to the Mahalanobis score.
    """
    if probabilities.ndim != 3 or logits.ndim != 3:
        raise ValueError("probabilities and logits must be [C, H, W].")
    if prediction.shape != ground_truth.shape or prediction.shape != probabilities.shape[1:]:
        raise ValueError("prediction, ground truth, and probabilities must share spatial shape.")

    entropy = normalized_entropy(probabilities)
    margin = probability_margin(probabilities)
    confidence = probabilities.max(axis=0)
    variation_ratio = 1.0 - confidence
    positive_probability = probabilities[positive_class_index]
    max_logit = logits.max(axis=0)
    predicted_class = logits.argmax(axis=0)
    height, width = prediction.shape

    upsampled = None
    if features is not None:
        if features.ndim != 3:
            raise ValueError("features must be [F, h, w].")
        rows = (np.arange(height) * features.shape[1] // height).clip(0, features.shape[1] - 1)
        columns = (np.arange(width) * features.shape[2] // width).clip(0, features.shape[2] - 1)
        upsampled = features[:, rows[:, None], columns[None, :]]

    labels, count = label_components(prediction, connectivity=connectivity)
    truth_labels, truth_count = label_components(ground_truth, connectivity=connectivity)

    observations: list[RegionObservation] = []
    overlaps: list[tuple[int, int, int]] = []
    for region_id in range(1, count + 1):
        selector = labels == region_id
        area = int(selector.sum())
        interior = _interior_mask(selector)
        boundary = selector & ~interior
        region_entropy = entropy[selector]
        overlapping = truth_labels[selector & ground_truth]
        observation = RegionObservation(
            region_id=region_id,
            area=area,
            ground_truth_overlap_pixels=int(overlapping.size),
        )
        observation.scores = {
            "one_minus_mean_max_softmax": float(1.0 - confidence[selector].mean()),
            "mean_normalized_entropy": float(region_entropy.mean()),
            "inverse_area": 1.0 / float(area),
        }
        rows_selected = np.argwhere(selector)
        bbox_height = int(rows_selected[:, 0].max() - rows_selected[:, 0].min() + 1)
        bbox_width = int(rows_selected[:, 1].max() - rows_selected[:, 1].min() + 1)
        observation.metaseg_features = [
            float(area),
            float(np.log(area)),
            float(boundary.sum()) / float(area),
            float(region_entropy.mean()),
            float(entropy[interior].mean()) if interior.any() else float(region_entropy.mean()),
            float(entropy[boundary].mean()) if boundary.any() else float(region_entropy.mean()),
            float(margin[selector].mean()),
            float(variation_ratio[selector].mean()),
            float(region_entropy.max()),
            float(margin[selector].min()),
            float(region_entropy.std()),
            float(positive_probability[selector].mean()),
            float(area) / float(bbox_height * bbox_width),
            float(rows_selected[:, 0].mean()) / float(height),
        ]
        observation.mean_max_logit = float(max_logit[selector].mean())
        classes, counts = np.unique(predicted_class[selector], return_counts=True)
        observation.predicted_class = int(classes[int(np.argmax(counts))])
        if upsampled is not None:
            observation.mean_feature = [
                float(value) for value in upsampled[:, selector].mean(axis=1)
            ]
        observations.append(observation)
        if overlapping.size:
            unique, counts = np.unique(overlapping, return_counts=True)
            for truth_id, overlap in zip(unique.tolist(), counts.tolist()):
                overlaps.append((region_id, int(truth_id), int(overlap)))
    return observations, list(range(1, truth_count + 1)), overlaps
