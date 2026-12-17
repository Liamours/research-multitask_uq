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
                    mask=region_mask,
                    area=len(coords),
                    bbox=bbox,
                )
            )
            region_id += 1
    return regions
