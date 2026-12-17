from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from torch import Tensor

from wbbs_lguq.common import RegionScore
from wbbs_lguq.postprocess.regions import Region2D


def to_numpy_image(image: Tensor, image_channel: int = 0) -> np.ndarray:
    tensor = image.detach().cpu().float()
    if tensor.ndim == 4:
        if not 0 <= image_channel < tensor.shape[1]:
            raise ValueError("image_channel is outside the available image channels.")
        tensor = tensor[0, image_channel]
    elif tensor.ndim == 3:
        if not 0 <= image_channel < tensor.shape[0]:
            raise ValueError("image_channel is outside the available image channels.")
        tensor = tensor[image_channel]
    if tensor.ndim != 2:
        raise ValueError(f"Expected grayscale image, got shape {tuple(tensor.shape)}")
    min_value = float(tensor.min().item())
    max_value = float(tensor.max().item())
    scale = max(max_value - min_value, 1e-8)
    normalized = ((tensor.numpy() - min_value) / scale * 255.0).clip(0, 255).astype(np.uint8)
    return normalized


def to_rgb(base: np.ndarray) -> np.ndarray:
    return np.stack([base, base, base], axis=-1)


def _overlay_mask(canvas: np.ndarray, mask: Tensor, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    bool_mask = mask.detach().cpu().numpy().astype(bool)
    if bool_mask.shape != canvas.shape[:2]:
        raise ValueError("Mask shape must match the image spatial shape.")
    result = canvas.copy().astype(np.float32)
    result[bool_mask] = (1.0 - alpha) * result[bool_mask] + alpha * np.array(color, dtype=np.float32)
    return result.clip(0, 255).astype(np.uint8)


# 9-point approximation of matplotlib's viridis, RGB 0-255 at t = 0, 0.125, ..., 1.0. Hand-rolled
# rather than imported: matplotlib is not installed in the SegFormer venv (confirmed), and this
# module has zero dependencies beyond numpy/torch/PIL, used from either backend's CLI.
_VIRIDIS_CONTROL_POINTS = np.array(
    [
        (68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142),
        (31, 158, 137), (53, 183, 121), (109, 205, 89), (253, 231, 37),
    ],
    dtype=np.float32,
)


def _viridis(normalized: np.ndarray) -> np.ndarray:
    """Map a [0, 1] array to RGB via a linearly-interpolated viridis approximation."""
    scaled = normalized.clip(0.0, 1.0) * (len(_VIRIDIS_CONTROL_POINTS) - 1)
    lower = np.floor(scaled).astype(np.int64).clip(0, len(_VIRIDIS_CONTROL_POINTS) - 2)
    fraction = (scaled - lower)[..., None]
    return _VIRIDIS_CONTROL_POINTS[lower] * (1 - fraction) + _VIRIDIS_CONTROL_POINTS[lower + 1] * fraction


def overlay_heatmap(canvas: np.ndarray, heatmap: Tensor, alpha: float = 0.6) -> np.ndarray:
    """Alpha-blend a continuous saliency/attention map onto an RGB canvas via a viridis colormap.

    Unlike ``_overlay_mask`` (boolean mask, one flat color), ``heatmap`` is continuous-valued and
    min-max normalized here before colormapping, since XAI methods report raw, unnormalized scores
    (see ``xai.gradients.input_gradient``) and normalization is a rendering choice, not part of the
    score itself.
    """
    array = heatmap.detach().cpu().float().numpy()
    if array.shape != canvas.shape[:2]:
        raise ValueError("heatmap shape must match the image spatial shape.")
    scale = max(float(array.max() - array.min()), 1e-8)
    normalized = (array - array.min()) / scale
    colored = _viridis(normalized)
    result = (1.0 - alpha) * canvas.astype(np.float32) + alpha * colored
    return result.clip(0, 255).astype(np.uint8)


def _draw_bbox(canvas: np.ndarray, bbox: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    y0, x0, y1, x1 = bbox
    canvas[y0 : y1 + 1, x0] = color
    canvas[y0 : y1 + 1, x1] = color
    canvas[y0, x0 : x1 + 1] = color
    canvas[y1, x0 : x1 + 1] = color


def render_segmentation_panel(
    image: Tensor,
    prediction: Tensor,
    ground_truth: Optional[Tensor] = None,
    filtered_prediction: Optional[Tensor] = None,
    pixel_uncertainty: Optional[Tensor] = None,
    regions: Optional[Sequence[Region2D]] = None,
    region_scores: Optional[Sequence[RegionScore]] = None,
    image_channel: int = 0,
) -> Dict[str, np.ndarray]:
    """Render deterministic panels for one image channel and 2D masks."""
    base = to_rgb(to_numpy_image(image, image_channel=image_channel))
    panels: Dict[str, np.ndarray] = {"image": base}
    panels["prediction_overlay"] = _overlay_mask(base, prediction, (255, 64, 64), 0.55)
    if ground_truth is not None:
        panels["ground_truth_overlay"] = _overlay_mask(base, ground_truth, (64, 255, 64), 0.55)
    if filtered_prediction is not None:
        panels["filtered_overlay"] = _overlay_mask(base, filtered_prediction, (64, 128, 255), 0.55)
    if pixel_uncertainty is not None:
        uncertainty = pixel_uncertainty.detach().cpu().float().numpy()
        if uncertainty.shape != base.shape[:2]:
            raise ValueError("pixel_uncertainty shape must match the image spatial shape.")
        scale = max(float(uncertainty.max(initial=0.0)), 1e-8)
        normalized = (uncertainty / scale * 255.0).clip(0, 255).astype(np.uint8)
        heat = np.zeros((*normalized.shape, 3), dtype=np.uint8)
        heat[..., 0] = normalized
        heat[..., 2] = 255 - normalized
        panels["pixel_uncertainty_heatmap"] = heat
    if regions is not None:
        annotated = panels["prediction_overlay"].copy()
        score_lookup = {}
        if region_scores is not None:
            score_lookup = {
                score.region_id: score.normalized_score if score.normalized_score is not None else score.score
                for score in region_scores
            }
        for region in regions:
            value = score_lookup.get(region.region_id, 0.0)
            color = (255, 255, 0) if value <= 1.0 else (255, 0, 255)
            _draw_bbox(annotated, region.bbox, color)
        panels["region_annotations"] = annotated
    return panels
