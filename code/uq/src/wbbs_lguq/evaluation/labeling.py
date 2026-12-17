"""Connected-component labelling with no SciPy dependency.

The two backends run in different virtual environments and only the nnU-Net one
has SciPy, so anything used on both sides of the nine-model comparison cannot
import ``scipy.ndimage``. The reference implementation in
``postprocess.regions.connected_components_2d`` is pure Python and materializes
a full mask per region, which is too slow for whole-split re-analysis at WBBS
resolution.

Predicted and ground-truth lesion masks are sparse here, a few hundred
foreground pixels in a 1024 x 256 image, so this labels only the foreground
coordinates with a union-find rather than scanning the full raster. Component
identifiers are assigned in raster order of each component's first pixel, which
is what ``connected_components_2d`` does, so the identifiers are interchangeable
with the ones already stored in this project's records.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

_OFFSETS_4 = ((-1, 0), (0, -1))
_OFFSETS_8 = ((-1, 0), (0, -1), (-1, -1), (-1, 1))


def _find(parent: list[int], node: int) -> int:
    root = node
    while parent[root] != root:
        root = parent[root]
    while parent[node] != root:
        parent[node], node = root, parent[node]
    return root


def label_components(mask: Tensor | np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Return an integer label image and the component count.

    Only previously seen neighbours are examined, so one raster pass plus a
    union-find is enough. Labels are renumbered afterwards so that component 1
    is the one whose first pixel comes first in raster order.
    """
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    if isinstance(mask, Tensor):
        array = mask.detach().to(device="cpu", dtype=torch.bool).numpy()
    else:
        array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {array.shape}.")

    labels = np.zeros(array.shape, dtype=np.int64)
    coordinates = np.argwhere(array)
    if coordinates.size == 0:
        return labels, 0

    offsets = _OFFSETS_8 if connectivity == 8 else _OFFSETS_4
    height, width = array.shape
    parent: list[int] = [0]
    provisional = 0
    for row, column in coordinates:
        row = int(row)
        column = int(column)
        neighbours = []
        for row_offset, column_offset in offsets:
            neighbour_row = row + row_offset
            neighbour_column = column + column_offset
            if 0 <= neighbour_row < height and 0 <= neighbour_column < width:
                value = labels[neighbour_row, neighbour_column]
                if value:
                    neighbours.append(_find(parent, int(value)))
        if not neighbours:
            provisional += 1
            parent.append(provisional)
            labels[row, column] = provisional
            continue
        smallest = min(neighbours)
        labels[row, column] = smallest
        for other in neighbours:
            if other != smallest:
                parent[other] = smallest

    # Renumber in raster order of each component's first pixel.
    renumbered: dict[int, int] = {}
    count = 0
    for row, column in coordinates:
        root = _find(parent, int(labels[int(row), int(column)]))
        if root not in renumbered:
            count += 1
            renumbered[root] = count
        labels[int(row), int(column)] = renumbered[root]
    return labels, count


def label_components_tensor(mask: Tensor, connectivity: int = 8) -> tuple[Tensor, int]:
    """Tensor-returning wrapper, for callers holding masks as tensors."""
    labels, count = label_components(mask, connectivity=connectivity)
    return torch.from_numpy(labels), count


def region_slices(labels: np.ndarray, count: int) -> list[np.ndarray]:
    """Boolean selectors for components 1..count, in identifier order."""
    return [labels == identifier for identifier in range(1, count + 1)]
