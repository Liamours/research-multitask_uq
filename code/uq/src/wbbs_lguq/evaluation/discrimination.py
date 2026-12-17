"""Region-level separation of true-positive from false-positive predictions.

These are the two metrics Schott et al. (2024) report for false-positive
filtering, ROC AUC and FPR95, expressed over predicted connected regions rather
than pixels. They are threshold-free, so they compare uncertainty scores on the
same axis as the source paper without depending on the frozen filtering
threshold this project applies separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, isfinite
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RegionDiscrimination:
    """Threshold-free separation quality for one score over one region pool."""

    true_positive_regions: int
    false_positive_regions: int
    roc_auc: float
    fpr_at_95_tpr: float
    tpr_threshold: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Rank ascending from 1, assigning tied values their average rank."""
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < ordered.size:
        stop = start + 1
        while stop < ordered.size and ordered[stop] == ordered[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop + 1)
        start = stop
    return ranks


def _validate(scores: Sequence[float], is_true_positive: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(is_true_positive, dtype=bool)
    if values.ndim != 1 or labels.ndim != 1 or values.shape != labels.shape:
        raise ValueError("scores and is_true_positive must be equally shaped 1D sequences.")
    if values.size == 0:
        raise ValueError("At least one region is required.")
    if not np.isfinite(values).all():
        raise ValueError("Region scores must be finite.")
    return values, labels


def region_roc_auc(scores: Sequence[float], is_true_positive: Sequence[bool]) -> float:
    """Probability that a false-positive region outscores a true-positive one.

    Scores are uncertainties, so a higher value should indicate a false
    positive. Ties contribute one half, which is the Mann-Whitney convention.
    """
    values, labels = _validate(scores, is_true_positive)
    true_positive_count = int(labels.sum())
    false_positive_count = int(values.size - true_positive_count)
    if true_positive_count == 0 or false_positive_count == 0:
        raise ValueError("ROC AUC needs at least one true-positive and one false-positive region.")
    ranks = _average_ranks(values)
    false_positive_rank_sum = float(ranks[~labels].sum())
    return (
        false_positive_rank_sum - false_positive_count * (false_positive_count + 1) / 2.0
    ) / (false_positive_count * true_positive_count)


def region_fpr_at_tpr(
    scores: Sequence[float],
    is_true_positive: Sequence[bool],
    target_tpr: float = 0.95,
) -> tuple[float, float]:
    """Fraction of false positives retained while retaining ``target_tpr`` of true positives.

    Regions are retained when their uncertainty falls at or below a threshold,
    matching this project's filtering rule. The threshold is the smallest score
    retaining at least ``target_tpr`` of true-positive regions. Returns the
    false-positive retention and the threshold that produced it.
    """
    if not 0.0 < target_tpr <= 1.0:
        raise ValueError("target_tpr must lie in (0, 1].")
    values, labels = _validate(scores, is_true_positive)
    true_positive_scores = np.sort(values[labels])
    false_positive_scores = values[~labels]
    if true_positive_scores.size == 0 or false_positive_scores.size == 0:
        raise ValueError("FPR at a fixed TPR needs both true-positive and false-positive regions.")
    index = min(ceil(target_tpr * true_positive_scores.size) - 1, true_positive_scores.size - 1)
    threshold = float(true_positive_scores[index])
    return float(np.mean(false_positive_scores <= threshold)), threshold


def region_discrimination(
    scores: Sequence[float],
    is_true_positive: Sequence[bool],
    target_tpr: float = 0.95,
) -> RegionDiscrimination:
    """Compute ROC AUC and FPR at a fixed TPR over one pool of predicted regions."""
    values, labels = _validate(scores, is_true_positive)
    false_positive_rate, threshold = region_fpr_at_tpr(values, labels, target_tpr)
    return RegionDiscrimination(
        true_positive_regions=int(labels.sum()),
        false_positive_regions=int(values.size - labels.sum()),
        roc_auc=region_roc_auc(values, labels),
        fpr_at_95_tpr=false_positive_rate,
        tpr_threshold=threshold,
    )


def normalized_shannon_entropy(probabilities: np.ndarray, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy divided by ``log(C)``, so values fall in ``[0, 1]``."""
    if probabilities.shape[axis] < 2:
        raise ValueError("Entropy needs at least two classes.")
    clipped = np.clip(probabilities, eps, None)
    entropy = -(clipped * np.log(clipped)).sum(axis=axis)
    return entropy / float(np.log(probabilities.shape[axis]))


def inverse_area_score(areas: Sequence[int]) -> list[float]:
    """Treat a small predicted region as uncertain, for the size-confound control.

    Region area correlates strongly with gradient uncertainty in this project
    (see `context/general/exploratory-uq-analyses.md`), so a size-only score is
    the control that shows whether a gradient method adds signal beyond size.
    """
    values = [int(area) for area in areas]
    if any(area <= 0 for area in values):
        raise ValueError("Region areas must be positive.")
    return [1.0 / float(area) for area in values]


def percentile_95(values: Sequence[float]) -> float:
    """P95 of a reference pool, matching `common.normalize_scores` interpolation."""
    reference = np.asarray(values, dtype=np.float64)
    if reference.size == 0:
        raise ValueError("A non-empty reference pool is required.")
    if not np.isfinite(reference).all() or (reference < 0).any():
        raise ValueError("Reference scores must be finite and non-negative.")
    result = float(np.quantile(reference, 0.95))
    if not isfinite(result) or result <= 0:
        raise ValueError("The reference P95 must be finite and positive.")
    return result
