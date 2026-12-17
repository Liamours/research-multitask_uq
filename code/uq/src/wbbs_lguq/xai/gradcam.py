"""Grad-CAM (Selvaraju et al. 2017) and Grad-CAM++ (Chattopadhyay et al. 2018).

Consolidates the recipe duplicated across 5 scripts under scripts/analysis/ (hook an activation,
backward on a class-score scalar, weight-and-sum channels, upsample, normalize) into one place.
Unlike xai.gradients, which differentiates w.r.t. the input image, this differentiates w.r.t. a
*hooked decoder activation* - the target module is a required, caller-resolved parameter (see
wbbs_lguq.evaluation.scoring_run.gradient_target), so this module stays ignorant of backend/model
naming concepts.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from wbbs_lguq.models.adapters import BaseSegmentationAdapter

__all__ = ["grad_cam", "grad_cam_plusplus"]

Target = str  # "sum" | "masked_mean"


def _target_scalar(probabilities: Tensor, class_index: int, target: Target, mask: Optional[Tensor]) -> Tensor:
    if not 0 <= class_index < probabilities.shape[1]:
        raise ValueError(f"class_index={class_index} is invalid for {probabilities.shape[1]} classes.")
    channel = probabilities[:, class_index]
    if target == "sum":
        return channel.sum()
    if target == "masked_mean":
        if mask is None:
            raise ValueError("target='masked_mean' requires mask.")
        mask_float = mask.to(dtype=channel.dtype, device=channel.device)
        return (channel * mask_float).sum() / mask_float.sum().clamp_min(1.0)
    raise ValueError(f"Unknown target {target!r}. Expected 'sum' or 'masked_mean'.")


def _slice_to_one_view(tensor: Tensor, adapter: BaseSegmentationAdapter, probabilities: Tensor) -> Tensor:
    """SegFormer's hooked activation spans both anatomical views along width, since the model is fed
    the concatenated pair; nnU-Net's does not, since it stacks views as channels instead. Detected
    from shape rather than backend name, so it degrades correctly for any future backend with the
    same width-doubling layout. Previously a real, measured bug when skipped (Grad-CAM-to-mask
    correlation near zero instead of the expected ~0.84) - see run_segformer_interpretability.py.
    """
    if tensor.shape[-1] != 2 * probabilities.shape[-1]:
        return tensor
    view = getattr(adapter, "view", None)
    if view not in ("anterior", "posterior"):
        raise AttributeError(
            "Hooked activation is double-width but adapter has no resolvable `.view` attribute; "
            "cannot determine which half corresponds to this adapter's view."
        )
    half = tensor.shape[-1] // 2
    return tensor[..., :half] if view == "anterior" else tensor[..., half:]


def _hooked_activation_and_gradient(
    adapter: BaseSegmentationAdapter,
    image: Tensor,
    class_index: int,
    target_name: str,
    target: Target,
    mask: Optional[Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    module = adapter.target_modules()[target_name]
    captured: dict[str, Tensor] = {}
    handle = module.register_forward_hook(lambda _m, _i, out: captured.__setitem__("activation", out))
    try:
        with torch.inference_mode(False), torch.enable_grad():
            logits = adapter.forward(image)
            probabilities = adapter.probabilities(logits)
            target_scalar = _target_scalar(probabilities, class_index, target, mask)
            gradient, = torch.autograd.grad(target_scalar, captured["activation"])
    finally:
        handle.remove()
    activation = captured["activation"].detach()
    activation_view = _slice_to_one_view(activation, adapter, probabilities)
    gradient_view = _slice_to_one_view(gradient, adapter, probabilities)
    return activation_view, gradient_view, probabilities


def _upsample_and_normalize(cam: Tensor, spatial_size: tuple[int, int]) -> Tensor:
    cam = F.interpolate(cam, size=spatial_size, mode="bilinear", align_corners=False)[0, 0]
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def grad_cam(
    adapter: BaseSegmentationAdapter,
    image: Tensor,
    class_index: int,
    target_name: str,
    target: Target = "sum",
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Grad-CAM. Returns ``[H, W]``, range ``[0, 1]``.

    ``target="sum"`` sums the class probability over the whole image (matches the correlation-table
    scripts); ``target="masked_mean"`` averages it over ``mask`` instead (matches the
    feature-embedding-coverage script).
    """
    activation, gradient, probabilities = _hooked_activation_and_gradient(
        adapter, image, class_index, target_name, target, mask
    )
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    return _upsample_and_normalize(cam, tuple(probabilities.shape[-2:]))


def grad_cam_plusplus(
    adapter: BaseSegmentationAdapter,
    image: Tensor,
    class_index: int,
    target_name: str,
    target: Target = "sum",
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Grad-CAM++ (Chattopadhyay et al. 2018). Same single backward pass as :func:`grad_cam`, just a
    per-pixel alpha-weighted channel importance instead of a global per-channel mean - catches
    multiple co-occurring lesions in one map better than vanilla Grad-CAM's coarser weighting.
    Returns ``[H, W]``, range ``[0, 1]``.
    """
    activation, gradient, probabilities = _hooked_activation_and_gradient(
        adapter, image, class_index, target_name, target, mask
    )
    gradient_sq = gradient.pow(2)
    gradient_cu = gradient.pow(3)
    alpha_denominator = 2.0 * gradient_sq + (activation * gradient_cu).sum(dim=(2, 3), keepdim=True)
    alpha_denominator = torch.where(alpha_denominator != 0, alpha_denominator, torch.ones_like(alpha_denominator))
    alpha = gradient_sq / alpha_denominator
    weights = (F.relu(gradient) * alpha).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    return _upsample_and_normalize(cam, tuple(probabilities.shape[-2:]))
