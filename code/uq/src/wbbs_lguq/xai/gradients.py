"""Gradient-of-output-w.r.t.-input saliency: vanilla gradient (Simonyan et al. 2013), SmoothGrad
(Smilkov et al. 2017), and Integrated Gradients (Sundararajan et al. 2017).

Every existing gradient path in this package (``lguq``, ``pguq``) differentiates w.r.t. model
*parameters* or a hooked *activation* (see ``xai.gradcam``). This module differentiates w.r.t. the
*input image* instead, following the same differentiable-forward-pass idiom as
``lguq.scorer.LocalGradientsUQ.gradient_l1_norm``.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from wbbs_lguq.models.adapters import BaseSegmentationAdapter

__all__ = ["input_gradient", "smoothgrad", "integrated_gradients"]


def _class_probability_sum(adapter: BaseSegmentationAdapter, image: Tensor, class_index: int) -> Tensor:
    logits = adapter.forward(image)
    probabilities = adapter.probabilities(logits)
    if not 0 <= class_index < probabilities.shape[1]:
        raise ValueError(f"class_index={class_index} is invalid for {probabilities.shape[1]} classes.")
    return probabilities[:, class_index].sum()


def _validate_image(image: Tensor) -> None:
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(f"Expected a single BCHW image [1, C, H, W], got {tuple(image.shape)}.")


def _raw_gradient(adapter: BaseSegmentationAdapter, image: Tensor, class_index: int) -> Tensor:
    """Signed gradient of the summed class probability w.r.t. every input pixel, unreduced [1, C, H, W]."""
    leaf = image.detach().clone().requires_grad_(True)
    with torch.inference_mode(False), torch.enable_grad():
        target = _class_probability_sum(adapter, leaf, class_index)
        gradient, = torch.autograd.grad(target, leaf)
    return gradient.detach()


def input_gradient(adapter: BaseSegmentationAdapter, image: Tensor, class_index: int) -> Tensor:
    """Vanilla gradient of the summed class probability w.r.t. each input pixel.

    Returns ``[H, W]``, raw scale (not normalized — zero is meaningful here, unlike Grad-CAM's
    ReLU'd output), channel-reduced by ``abs().amax(dim=1)`` so a strong response in either the
    anterior or posterior channel survives the reduction.
    """
    _validate_image(image)
    return _raw_gradient(adapter, image, class_index).abs().amax(dim=1)[0]


def smoothgrad(
    adapter: BaseSegmentationAdapter,
    image: Tensor,
    class_index: int,
    n_samples: int = 25,
    noise_sigma: float = 0.15,
) -> Tensor:
    """Mean vanilla gradient over ``n_samples`` Gaussian-noised copies of ``image``.

    ``noise_sigma`` is a fraction of the image's own dynamic range (``image.max() - image.min()``),
    not an absolute value, so it means the same thing whether ``image`` is nnU-Net's z-scored input
    or SegFormer's ImageNet-style-normalized one. Same raw-scale, ``abs().amax(dim=1)`` contract as
    :func:`input_gradient`.
    """
    _validate_image(image)
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    scale = float(image.max() - image.min()) * noise_sigma
    accumulated = torch.zeros_like(image)
    for _ in range(n_samples):
        noised = image + torch.randn_like(image) * scale
        accumulated += _raw_gradient(adapter, noised, class_index)
    return (accumulated / n_samples).abs().amax(dim=1)[0]


def integrated_gradients(
    adapter: BaseSegmentationAdapter,
    image: Tensor,
    class_index: int,
    baseline: Optional[Tensor] = None,
    n_steps: int = 50,
) -> Tensor:
    """Riemann-sum path integral of the gradient from ``baseline`` to ``image``.

    Returns ``[H, W]``, channel-reduced by **signed** ``.sum(dim=1)`` — not ``abs().amax()`` like
    :func:`input_gradient`/:func:`smoothgrad` — because IG's completeness axiom (attributions sum to
    ``class_probability_sum(image) - class_probability_sum(baseline)``) only holds under summation;
    reducing by absolute max would silently break that guarantee.
    """
    _validate_image(image)
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    if baseline is None:
        baseline = torch.zeros_like(image)
    elif baseline.shape != image.shape:
        raise ValueError(f"baseline shape {tuple(baseline.shape)} must match image shape {tuple(image.shape)}.")

    accumulated = torch.zeros_like(image)
    for step in range(1, n_steps + 1):
        interpolated = baseline + (step / n_steps) * (image - baseline)
        accumulated += _raw_gradient(adapter, interpolated, class_index)
    average_gradient = accumulated / n_steps
    return ((image - baseline) * average_gradient).sum(dim=1)[0]
