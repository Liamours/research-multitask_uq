"""SegFormer attention-entropy maps: per-query attention concentration, not attribution.

SegFormer-only - nnU-Net exposes no attention weights. Not attention rollout either: MiT's
spatially reduced attention produces rectangular query-by-reduced-key matrices at most stages, so
rollout's depth-wise square-matrix multiplication does not apply. This measures how focused one
position's attention is, a different question from which input drove the prediction (xai.gradcam
answers that one). Relocated from scripts/analysis/run_segformer_attention.py, which now imports
this module instead of defining the same logic inline.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from wbbs_lguq.integrations.backend import ResolvedLesionModel

__all__ = ["attention_entropy", "enable_eager_attention", "query_entropy_map", "verify_kernel_swap"]

STAGE_OF_BLOCK = [0] * 3 + [1] * 4 + [2] * 6 + [3] * 3   # MiT-B2 depths


def _require_segformer(resolved: ResolvedLesionModel, function_name: str) -> None:
    if resolved.backend != "segformer":
        raise ValueError(
            f"{function_name} is SegFormer-only: nnU-Net has no attention weights to read."
        )


def enable_eager_attention(hf_model) -> None:
    """Switch the HF backbone to the 'eager' attention kernel.

    The default 'sdpa' kernel cannot return attention weights: asking for them yields an empty
    list rather than an error, so this must run before requesting ``output_attentions=True``.
    """
    try:
        hf_model.set_attn_implementation("eager")
    except Exception:  # noqa: BLE001 - older transformers expose only the config field
        hf_model.config._attn_implementation = "eager"


def verify_kernel_swap(resolved: ResolvedLesionModel, image: Tensor) -> tuple[float, float]:
    """Confirm switching to the eager kernel leaves the segmentation unchanged.

    Compares class probabilities and the predicted label map, not the raw hidden state: sdpa and
    eager use different accumulation orders, so a float32 hidden state differs at the 1e-3 level
    without anything being wrong, and the hidden state is not what gets published.

    Returns the largest probability change and the fraction of pixels whose predicted label changes.
    Leaves the backbone in eager mode on return (the last call this function makes internally).
    """
    _require_segformer(resolved, "verify_kernel_swap")
    hf_model = resolved.model.backbone.model
    with torch.no_grad():
        try:
            hf_model.set_attn_implementation("sdpa")
        except Exception:  # noqa: BLE001
            hf_model.config._attn_implementation = "sdpa"
        baseline = resolved.adapter.probabilities(resolved.adapter.forward(image))
        enable_eager_attention(hf_model)
        eager = resolved.adapter.probabilities(resolved.adapter.forward(image))
    probability_shift = float((eager - baseline).abs().max().item())
    label_shift = float((eager.argmax(dim=1) != baseline.argmax(dim=1)).float().mean().item())
    return probability_shift, label_shift


def query_entropy_map(attention: Tensor, grid_hw: tuple[int, int]) -> Tensor:
    """Normalised entropy per query position, averaged over heads, reshaped onto the query grid.

    1.0 means the query spreads attention evenly over every key; 0.0 means it attends to one key.
    Normalising by log(n_keys) makes stages with different key counts comparable.
    """
    probabilities = attention.clamp_min(1e-12)
    entropy = -(probabilities * probabilities.log()).sum(dim=-1)      # [B, heads, queries]
    entropy = entropy.mean(dim=1)[0] / np.log(attention.shape[-1])    # [queries]
    height, width = grid_hw
    return entropy.reshape(height, width)


def attention_entropy(
    resolved: ResolvedLesionModel, image: Tensor, view: str,
) -> tuple[dict[int, Tensor], dict[int, list[float]]]:
    """Per-stage entropy maps for one image, sliced to ``view``, from a single forward pass.

    Requires the backbone already switched to the eager kernel (call ``enable_eager_attention`` or
    ``verify_kernel_swap`` once beforehand - this does not switch kernels itself, since that is a
    one-time per-model setup, not a per-image cost).

    Returns ``(stage_maps, stage_block_means)``:
    - ``stage_maps``: the *first* attention block's ``[h, w]`` entropy map per stage that reached it,
      at that block's native grid resolution (not upsampled - a caller wanting the finest stage
      aligned to the model's output resolution interpolates ``stage_maps[0]`` itself). Only the
      first block per stage, matching what the correlation and example-image pipeline in
      ``run_segformer_attention.py`` has always used, not an average across a stage's several blocks.
    - ``stage_block_means``: every block's scalar mean entropy, grouped by stage (multiple values per
      stage since a stage spans several blocks) - the source for the per-stage mean-entropy table.

    A stage is silently absent from either dict if no block's attention grid matched the expected
    stride-derived shape (skipped rather than guessed, matching the original inline logic).
    """
    _require_segformer(resolved, "attention_entropy")
    hf_model = resolved.model.backbone.model
    image_height, image_width = image.shape[-2], image.shape[-1]

    with torch.no_grad():
        encoder = hf_model(image, output_attentions=True, return_dict=True)

    stage_maps: dict[int, Tensor] = {}
    stage_block_means: dict[int, list[float]] = {}
    for block_index, attention in enumerate(encoder.attentions):
        stage = STAGE_OF_BLOCK[block_index]
        stride = 4 * (2 ** stage)
        grid_hw = (image_height // stride, image_width // stride)
        if grid_hw[0] * grid_hw[1] != attention.shape[2]:
            continue  # layout differs from the assumed stride, skip rather than guess
        entropy = query_entropy_map(attention.float().cpu(), grid_hw)
        half = entropy.shape[1] // 2
        entropy = entropy[:, :half] if view == "anterior" else entropy[:, half:]
        stage_maps.setdefault(stage, entropy)
        stage_block_means.setdefault(stage, []).append(float(entropy.mean()))

    return stage_maps, stage_block_means
