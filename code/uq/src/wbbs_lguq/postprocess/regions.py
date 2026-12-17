from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, List

import torch
from torch import Tensor


@dataclass(frozen=True)
class Region2D:
    region_id: int
    mask: Tensor
    area: int
    bbox: tuple[int, int, int, int]


def _neighbors(y: int, x: int, height: int, width: int, connectivity: int) -> Iterable[tuple[int, int]]:
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for dy, dx in offsets:
        ny = y + dy
        nx = x + dx
        if 0 <= ny < height and 0 <= nx < width:
            yield ny, nx


def connected_components_2d(mask: Tensor, connectivity: int = 8) -> List[Region2D]:
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    output_device = mask.device
    tensor_mask = mask.detach().to(device="cpu", dtype=torch.bool)
    if tensor_mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {tuple(tensor_mask.shape)}")
    height, width = tensor_mask.shape
    visited = torch.zeros_like(tensor_mask, dtype=torch.bool)
    regions: List[Region2D] = []
    region_id = 1

    for y in range(height):
        for x in range(width):
            if not tensor_mask[y, x] or visited[y, x]:
                continue
            queue: deque[tuple[int, int]] = deque([(y, x)])
            coords: List[tuple[int, int]] = []
            visited[y, x] = True
            while queue:
                cy, cx = queue.popleft()
                coords.append((cy, cx))
                for ny, nx in _neighbors(cy, cx, height, width, connectivity):
                    if tensor_mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            region_mask = torch.zeros_like(tensor_mask, dtype=torch.bool)
            ys = [coord[0] for coord in coords]
            xs = [coord[1] for coord in coords]
            for cy, cx in coords:
                region_mask[cy, cx] = True
            bbox = (min(ys), min(xs), max(ys), max(xs))
            regions.append(
                Region2D(
                    region_id=region_id,
                    mask=region_mask.to(device=output_device),
                    area=len(coords),
                    bbox=bbox,
                )
            )
            region_id += 1
    return regions


def fast_connected_components_2d(mask: Tensor, connectivity: int = 8) -> List[Region2D]:
    """Same output contract as ``connected_components_2d``, built from a sparse union-find labeller.

    ``connected_components_2d`` walks every pixel in Python and materializes a full-size mask per
    region, which costs seconds per 1024x256 case (see ``metrics/segmentation.py``'s note on the same
    cost) and dominates whole-split local gradient UQ sweeps. WBBS lesion and bone masks are sparse, so
    ``wbbs_lguq.evaluation.labeling.label_components`` labels only the foreground coordinates and is
    orders of magnitude faster; its docstring guarantees the same raster-order region identifiers as
    this module's reference BFS, pinned by ``tests/test_labeling.py``.

    The import is deferred to inside the function body rather than at module load time: this module
    is imported by ``wbbs_lguq/__init__.py`` before ``wbbs_lguq.evaluation`` exists, and
    ``wbbs_lguq/evaluation/__init__.py`` imports ``wbbs_filtering.py``, which imports this module. An
    eager top-level import here would deadlock that cycle at package import time.
    """
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    output_device = mask.device
    tensor_mask = mask.detach().to(device="cpu", dtype=torch.bool)
    if tensor_mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {tuple(tensor_mask.shape)}")

    from wbbs_lguq.evaluation.labeling import label_components

    labels, count = label_components(tensor_mask, connectivity=connectivity)
    labels_tensor = torch.from_numpy(labels)
    regions: List[Region2D] = []
    for region_id in range(1, count + 1):
        region_mask = labels_tensor == region_id
        ys, xs = torch.nonzero(region_mask, as_tuple=True)
        bbox = (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()))
        regions.append(
            Region2D(
                region_id=region_id,
                mask=region_mask.to(device=output_device),
                area=int(region_mask.sum().item()),
                bbox=bbox,
            )
        )
    return regions


def label_components_2d(mask: Tensor, connectivity: int = 8) -> tuple[Tensor, int]:
    """Return a label image and component count, numbered as ``connected_components_2d``.

    The breadth-first implementation above materializes a full mask per region,
    which is too slow and too memory-hungry for whole-split re-analysis at WBBS
    resolution. This returns the same labelling as a single integer image.
    ``tests/test_postprocess.py`` pins the equivalence, including the raster
    ordering of the identifiers.
    """
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    tensor_mask = mask.detach().to(device="cpu", dtype=torch.bool)
    if tensor_mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {tuple(tensor_mask.shape)}")
    try:
        from scipy.ndimage import label as _label
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("label_components_2d requires scipy.") from error
    import numpy as _np

    structure = _np.ones((3, 3), dtype=bool) if connectivity == 8 else _np.array(
        [[False, True, False], [True, True, True], [False, True, False]]
    )
    labels, count = _label(tensor_mask.numpy(), structure=structure)
    return torch.from_numpy(labels.astype("int64")), int(count)
