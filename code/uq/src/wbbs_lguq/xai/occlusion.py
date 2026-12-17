"""Occlusion sensitivity (Zeiler & Fergus 2014): the only XAI method here needing no gradients at
all - a tiled forward-pass sweep under ``torch.no_grad()``.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from wbbs_lguq.models.adapters import BaseSegmentationAdapter
from wbbs_lguq.xai.gradients import _class_probability_sum, _validate_image

__all__ = ["occlusion_sensitivity"]


def occlusion_sensitivity(
    adapter: BaseSegmentationAdapter,
    image: Tensor,
    class_index: int,
    patch_size: int = 16,
    stride: Optional[int] = None,
    baseline_value: Optional[float] = None,
) -> Tensor:
    """Importance per tile: how much the class score drops when that tile is occluded.

    Returns ``[H, W]``, raw scale (``baseline_score - occluded_score`` per tile, positive means
    occluding that tile hurt the prediction, i.e. the model relied on it). Expanded to full
    resolution by direct assignment, not interpolation - a tile boundary is a real measurement
    boundary, and smoothing across it would imply sub-tile resolution that was never measured.
    ``baseline_value`` defaults to the image's own mean rather than a literal 0.0, since nnU-Net's
    z-scored input and SegFormer's ImageNet-style-normalized input don't share a meaningful zero.
    Overlapping tiles (``stride < patch_size``) are averaged, not overwritten.
    """
    _validate_image(image)
    if patch_size < 1:
        raise ValueError("patch_size must be at least 1.")
    step = stride if stride is not None else patch_size
    if step < 1:
        raise ValueError("stride must be at least 1.")
    fill_value = float(image.mean()) if baseline_value is None else baseline_value

    height, width = image.shape[-2:]
    with torch.no_grad():
        baseline_score = float(_class_probability_sum(adapter, image, class_index))

        score_sum = torch.zeros(height, width, dtype=torch.float32)
        coverage = torch.zeros(height, width, dtype=torch.float32)
        for y0 in range(0, height, step):
            y1 = min(y0 + patch_size, height)
            for x0 in range(0, width, step):
                x1 = min(x0 + patch_size, width)
                occluded = image.clone()
                occluded[..., y0:y1, x0:x1] = fill_value
                occluded_score = float(_class_probability_sum(adapter, occluded, class_index))
                score_sum[y0:y1, x0:x1] += baseline_score - occluded_score
                coverage[y0:y1, x0:x1] += 1.0

    return score_sum / coverage.clamp_min(1.0)
