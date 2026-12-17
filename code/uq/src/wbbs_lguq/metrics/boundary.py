"""Boundary-distance segmentation metrics: HD95, ASSD, and normalized surface Dice.

Overlap metrics (Dice, IoU) saturate on small structures and say nothing about how far a
wrong boundary sits from the right one. WBBS lesions are small relative to the image, so
boundary metrics are the standard complement reviewers expect alongside Dice.

``scipy`` is imported lazily, matching ``evaluation/significance.py``, so importing this
module never forces the dependency on callers that only want the overlap metrics in
``segmentation.py``.

**Empty-mask convention, deliberately different from Dice.** ``dice_score`` returns 1.0
when both masks are empty. A distance between two empty point sets is undefined, so every
function here returns ``nan`` when either mask is empty, and callers should aggregate with
a nan-aware mean. This matters on this dataset: roughly 94.5 of 293 case-units per
configuration contain no lesion of the selected class (see
``context/uq/baseline-comparison-results.md``), and folding those in as 0.0 distance would
manufacture a boundary agreement that was never measured.

Distances are in pixels. WBBS images are stored without physical spacing metadata in the
paths this project reads, so no millimetre conversion is applied; report the unit as pixels
rather than implying a physical distance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch import Tensor


@dataclass(frozen=True)
class BoundaryMetrics:
    hausdorff_95: float
    average_symmetric_surface_distance: float
    normalized_surface_dice: float
    tolerance_px: float


def _as_bool_array(mask: Tensor) -> np.ndarray:
    array = mask.detach().cpu().numpy()
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {array.shape}.")
    return array.astype(bool)


def _surface(mask: np.ndarray) -> np.ndarray:
    """Boundary pixels: foreground pixels with at least one background 4-neighbour.

    ``border_value=1`` on the erosion keeps a mask that touches the image edge from
    reporting that edge as boundary, which would otherwise inflate every distance for
    lesions running off the frame.
    """
    from scipy import ndimage

    structure = ndimage.generate_binary_structure(2, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=1)
    return mask & ~eroded


def _directed_distances(source_surface: np.ndarray, target_surface: np.ndarray) -> np.ndarray:
    """Distance from every pixel of ``source_surface`` to the nearest ``target_surface`` pixel."""
    from scipy import ndimage

    distance_field = ndimage.distance_transform_edt(~target_surface)
    return distance_field[source_surface]


def _symmetric_distances(prediction: Tensor, target: Tensor) -> tuple[np.ndarray, np.ndarray] | None:
    predicted_mask = _as_bool_array(prediction)
    target_mask = _as_bool_array(target)
    if predicted_mask.shape != target_mask.shape:
        raise ValueError("prediction and target must have the same shape.")
    if not predicted_mask.any() or not target_mask.any():
        return None

    predicted_surface = _surface(predicted_mask)
    target_surface = _surface(target_mask)
    if not predicted_surface.any() or not target_surface.any():
        return None

    return (
        _directed_distances(predicted_surface, target_surface),
        _directed_distances(target_surface, predicted_surface),
    )


def hausdorff_distance_95(prediction: Tensor, target: Tensor) -> float:
    """95th-percentile symmetric Hausdorff distance in pixels.

    The 95th percentile rather than the maximum, because a single stray pixel otherwise
    dominates the maximum and makes the metric unusable for comparing models.
    """
    distances = _symmetric_distances(prediction, target)
    if distances is None:
        return float("nan")
    forward, backward = distances
    return float(np.percentile(np.concatenate((forward, backward)), 95))


def average_symmetric_surface_distance(prediction: Tensor, target: Tensor) -> float:
    """Mean symmetric surface distance in pixels."""
    distances = _symmetric_distances(prediction, target)
    if distances is None:
        return float("nan")
    forward, backward = distances
    return float(np.concatenate((forward, backward)).mean())


def normalized_surface_dice(prediction: Tensor, target: Tensor, tolerance_px: float = 2.0) -> float:
    """Fraction of both surfaces lying within ``tolerance_px`` of the other surface.

    Nikolov et al.'s surface Dice requires a task-specific tolerance standing in for
    acceptable inter-rater boundary disagreement; there is no universal value. The 2.0 px
    default here is a stated reporting choice, not a derived constant, and must be quoted
    alongside any NSD number. No inter-rater study exists for this dataset's pseudo-labels
    (see ``repo/pseudo_label_generation/``), so the tolerance cannot be calibrated from
    annotation variability and a sensitivity sweep is the honest substitute.
    """
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be non-negative.")
    distances = _symmetric_distances(prediction, target)
    if distances is None:
        return float("nan")
    forward, backward = distances
    within = int((forward <= tolerance_px).sum() + (backward <= tolerance_px).sum())
    total = forward.size + backward.size
    return float(within / total)


def boundary_metrics(prediction: Tensor, target: Tensor, tolerance_px: float = 2.0) -> BoundaryMetrics:
    """All three boundary metrics from one distance computation.

    Prefer this over calling the three functions separately; each of those recomputes the
    distance transforms, which dominate the cost.
    """
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be non-negative.")
    distances = _symmetric_distances(prediction, target)
    if distances is None:
        return BoundaryMetrics(
            hausdorff_95=float("nan"),
            average_symmetric_surface_distance=float("nan"),
            normalized_surface_dice=float("nan"),
            tolerance_px=tolerance_px,
        )
    forward, backward = distances
    combined = np.concatenate((forward, backward))
    within = int((forward <= tolerance_px).sum() + (backward <= tolerance_px).sum())
    return BoundaryMetrics(
        hausdorff_95=float(np.percentile(combined, 95)),
        average_symmetric_surface_distance=float(combined.mean()),
        normalized_surface_dice=float(within / combined.size),
        tolerance_px=tolerance_px,
    )
