"""Test-time augmentation: average a clean and a mirrored forward pass into one better mask.

Reuses ``mirror_paired_views`` (``wbbs_lguq.evaluation.scoring_run``), which already solved the
backend-specific flip logic - nnU-Net stacks views as channels (a plain flip works), SegFormer
concatenates them along width (a naive flip swaps anterior and posterior, a real bug fixed there
once already). That function is currently only used to measure TTA *variance* as an uncertainty
score (``evaluation/tta_recompute.py``); this module reuses the same flip for *averaging* instead,
to actually improve the predicted mask rather than just characterize its instability.
"""
from __future__ import annotations

import torch
from torch import Tensor

from wbbs_lguq.models.adapters import BaseSegmentationAdapter

__all__ = ["mirror_average"]


def mirror_average(adapter: BaseSegmentationAdapter, image: Tensor, views_along_width: bool) -> Tensor:
    """Average the adapter's softmax probabilities on ``image`` and its mirrored counterpart.

    Returns ``[B, C, H, W]`` probabilities (not a mask) - argmax is the caller's job, matching the
    project's convention of returning raw scores and letting callers decide what to do next. The
    adapter's own ``forward`` already slices to one anatomical view, so the mirrored pass needs a
    plain width flip to undo, not ``mirror_paired_views`` again - that function only applies to the
    still-paired *input*.
    """
    # Lazy import: evaluation.scoring_run pulls in lguq.scorer, which imports postprocess.regions -
    # a module-level import here would be a circular import back into this package's own __init__.
    from wbbs_lguq.evaluation.scoring_run import mirror_paired_views

    with torch.no_grad():
        clean_probabilities = adapter.probabilities(adapter.forward(image))
        mirrored_image = mirror_paired_views(image, views_along_width)
        mirrored_probabilities = adapter.probabilities(adapter.forward(mirrored_image))
        unmirrored_probabilities = torch.flip(mirrored_probabilities, dims=[-1])
    return (clean_probabilities + unmirrored_probabilities) / 2.0
