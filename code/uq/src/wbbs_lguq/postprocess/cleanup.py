"""Post-hoc mask cleanup: drop implausibly small connected components.

Backend-agnostic - operates on a saved prediction mask (from either backend's PNG output), not a
live model. Pure numpy, no scipy/cv2, so it runs in either venv (matches this package's own
zero-dependency design).
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = ["remove_small_components", "clean_lesion_prediction_folder"]


def remove_small_components(
    mask: np.ndarray,
    min_pixels: int,
    target_labels: Iterable[int] | None = None,
) -> np.ndarray:
    """Zero out any connected component smaller than ``min_pixels``, per label.

    Deliberately a size *threshold*, not "keep only the largest component": WBBS cases can have
    multiple real, separate lesions, so keeping just the single biggest region per label would
    delete genuine smaller lesions along with the false-positive noise this is meant to remove.

    ``target_labels`` restricts cleanup to specific label values (e.g. just the malignant class);
    ``None`` cleans every non-background label present in ``mask``.
    """
    if min_pixels <= 1:
        return np.asarray(mask).copy()

    labels = np.asarray(mask)
    cleaned = labels.copy()
    candidate_labels = (
        {int(label) for label in target_labels} if target_labels is not None else set(np.unique(labels).tolist())
    )
    candidate_labels.discard(0)
    visited = np.zeros(labels.shape, dtype=bool)

    for label in sorted(candidate_labels):
        ys, xs = np.where((labels == label) & ~visited)
        for start_y, start_x in zip(ys.tolist(), xs.tolist()):
            if visited[start_y, start_x] or labels[start_y, start_x] != label:
                continue
            component = _flood_fill(labels, visited, start_y, start_x, label)
            if len(component) < min_pixels:
                for y, x in component:
                    cleaned[y, x] = 0
    return cleaned


def clean_lesion_prediction_folder(
    source_dir: Path,
    destination_dir: Path,
    thresholds: dict[tuple[str, int], int],
) -> int:
    """Apply `remove_small_components` to every predicted mask under `source_dir`, writing cleaned
    copies to `destination_dir`.

    Layout is `<view>/<case_id>.png` on both sides, matching `nnUNetv2_evaluate_multitask`'s own
    prediction layout with the task already selected by the caller. `thresholds` maps
    `(view, label_value)` to that label's min_pixels cutoff in that view; a pair absent from
    `thresholds` (e.g. too few validation true positives to fit one, see
    `viz.records.fit_min_pixels_threshold`) is left untouched, not zeroed - a missing threshold must
    never look like a threshold of zero.

    Each present label gets its own `remove_small_components` call, restricted via `target_labels`
    and chained onto the previous label's output: different lesion classes can warrant different
    cutoffs (a small benign lesion is not the same evidence as a small malignant one), and
    `remove_small_components` only takes one `min_pixels` value per call.

    Returns the number of files written.
    """
    written = 0
    for view_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
        view = view_dir.name
        destination_view_dir = destination_dir / view
        destination_view_dir.mkdir(parents=True, exist_ok=True)
        labels_for_view = sorted({label for (v, label) in thresholds if v == view})
        for source_file in sorted(view_dir.glob("*.png")):
            mask = np.asarray(Image.open(source_file).convert("L"))
            for label_value in labels_for_view:
                mask = remove_small_components(mask, thresholds[(view, label_value)],
                                               target_labels=[label_value])
            Image.fromarray(mask.astype(np.uint8), mode="L").save(
                destination_view_dir / source_file.name)
            written += 1
    return written


def _flood_fill(labels: np.ndarray, visited: np.ndarray, start_y: int, start_x: int, label: int) -> list[tuple[int, int]]:
    height, width = labels.shape
    stack = [(start_y, start_x)]
    component: list[tuple[int, int]] = []
    visited[start_y, start_x] = True

    while stack:
        y, x = stack.pop()
        component.append((y, x))
        for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if next_y < 0 or next_y >= height or next_x < 0 or next_x >= width:
                continue
            if visited[next_y, next_x] or labels[next_y, next_x] != label:
                continue
            visited[next_y, next_x] = True
            stack.append((next_y, next_x))
    return component
