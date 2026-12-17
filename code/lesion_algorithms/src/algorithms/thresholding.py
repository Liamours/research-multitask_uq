from __future__ import annotations

import time
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from src.datasets.bbox import BBox


@dataclass(frozen=True)
class AlgorithmResult:
    roi_mask: np.ndarray
    elapsed_ms: float
    details: dict[str, Any]
    write_bbox: BBox | None = None
    write_mask: np.ndarray | None = None


def _crop_roi(image: np.ndarray, bbox: BBox) -> np.ndarray:
    return image[bbox.ymin : bbox.ymax, bbox.xmin : bbox.xmax].copy()


def _expand_bbox(
    bbox: BBox,
    image_shape: tuple[int, int],
    scale_x: float,
    scale_y: float,
    pad_x: int,
    pad_y: int,
) -> BBox:
    h, w = image_shape
    cx = (bbox.xmin + bbox.xmax) / 2.0
    cy = (bbox.ymin + bbox.ymax) / 2.0
    target_w = max(bbox.width, int(round(bbox.width * scale_x))) + 2 * int(pad_x)
    target_h = max(bbox.height, int(round(bbox.height * scale_y))) + 2 * int(pad_y)
    xmin = int(round(cx - target_w / 2.0))
    ymin = int(round(cy - target_h / 2.0))
    xmax = xmin + target_w
    ymax = ymin + target_h
    if xmin < 0:
        xmax -= xmin
        xmin = 0
    if ymin < 0:
        ymax -= ymin
        ymin = 0
    if xmax > w:
        xmin -= xmax - w
        xmax = w
    if ymax > h:
        ymin -= ymax - h
        ymax = h
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(w, xmax)
    ymax = min(h, ymax)
    return BBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, label=bbox.label)


def _empty_roi_mask(bbox: BBox) -> np.ndarray:
    return np.zeros((bbox.height, bbox.width), dtype=np.uint8)


def _binary(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.uint8) * 255


def _ellipse_kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _peak_ellipse_roi(roi: np.ndarray) -> np.ndarray:
    mask = np.zeros_like(roi, dtype=np.uint8)
    if roi.size == 0:
        return mask
    y_peak, x_peak = np.unravel_index(int(np.argmax(roi)), roi.shape)
    h, w = roi.shape
    axes = (max(2, w // 5), max(2, h // 5))
    cv2.ellipse(mask, (int(x_peak), int(y_peak)), axes, 0, 0, 360, 255, -1)
    return mask


def _bbox_coverage(roi_mask: np.ndarray) -> float:
    if roi_mask.size == 0:
        return 0.0
    return float(np.count_nonzero(roi_mask)) / float(roi_mask.shape[0] * roi_mask.shape[1])


def _border_touch_fraction(roi_mask: np.ndarray) -> float:
    if roi_mask.size == 0:
        return 0.0
    binary = roi_mask > 0
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    return float(np.mean(border))


def _clean_roi_mask(roi_mask: np.ndarray) -> np.ndarray:
    if roi_mask.max() == 0:
        return roi_mask
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_mask.astype(np.uint8), 8)
    if n_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        roi_mask = ((labels == largest) * 255).astype(np.uint8)
    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(roi_mask)
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
        roi_mask = filled
    ksize = 3 if min(roi_mask.shape[:2]) >= 6 else 1
    if ksize > 1:
        kernel = _ellipse_kernel(ksize)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return roi_mask


def _smooth_percentile_roi(roi: np.ndarray, percentile_value: float = 85.0) -> np.ndarray:
    if roi.size == 0:
        return np.zeros_like(roi, dtype=np.uint8)
    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=1.5, sigmaY=1.5)
    threshold_value = np.percentile(blurred, percentile_value)
    roi_mask = (blurred >= threshold_value).astype(np.uint8) * 255
    return _clean_roi_mask(roi_mask)


def _normalize_roi(roi: np.ndarray) -> np.ndarray:
    roi_float = roi.astype(np.float32)
    if roi_float.size == 0:
        return roi_float
    min_value = float(roi_float.min())
    max_value = float(roi_float.max())
    if max_value <= min_value:
        return np.zeros_like(roi_float, dtype=np.float32)
    return (roi_float - min_value) / (max_value - min_value)


def _peak_connected_component(binary: np.ndarray, peak_xy: tuple[int, int]) -> np.ndarray:
    if binary.max() == 0:
        return binary
    peak_x, peak_y = peak_xy
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    peak_label = int(labels[peak_y, peak_x]) if 0 <= peak_y < labels.shape[0] and 0 <= peak_x < labels.shape[1] else 0
    if peak_label > 0:
        return ((labels == peak_label) * 255).astype(np.uint8)
    if n_labels <= 1:
        return binary
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == largest) * 255).astype(np.uint8)


def _bbox_iou_component(
    binary: np.ndarray,
    bbox_rect: tuple[int, int, int, int],
) -> np.ndarray:
    if binary.max() == 0:
        return binary
    x0, y0, x1, y1 = bbox_rect
    bbox_mask = np.zeros_like(binary, dtype=np.uint8)
    bbox_mask[y0:y1, x0:x1] = 1
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    if n_labels <= 1:
        return binary

    best_label = 0
    best_iou = -1.0
    best_intersection = -1
    best_area = -1
    for label_id in range(1, int(n_labels)):
        component = labels == label_id
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        intersection = int(np.count_nonzero(component & (bbox_mask > 0)))
        union = int(area + np.count_nonzero(bbox_mask) - intersection)
        iou = float(intersection) / float(union) if union > 0 else 0.0
        if (
            iou > best_iou
            or (iou == best_iou and intersection > best_intersection)
            or (iou == best_iou and intersection == best_intersection and area > best_area)
        ):
            best_label = label_id
            best_iou = iou
            best_intersection = intersection
            best_area = area
    if best_label <= 0:
        return binary
    return ((labels == best_label) * 255).astype(np.uint8)


def _fallback_nonempty_roi(roi: np.ndarray, fallback_percentile: float) -> tuple[np.ndarray, str]:
    smooth_mask = _smooth_percentile_roi(roi, percentile_value=fallback_percentile)
    if smooth_mask.max() > 0:
        return smooth_mask, "percentile_fallback"

    for percentile_value in (85.0, 75.0, 65.0, 55.0):
        threshold_value = float(np.percentile(roi, percentile_value))
        candidate = _binary(roi >= threshold_value)
        peak_y, peak_x = np.unravel_index(int(np.argmax(roi)), roi.shape)
        candidate = _peak_connected_component(candidate, (peak_x, peak_y))
        candidate = _clean_roi_mask(candidate)
        if candidate.max() > 0:
            return candidate, f"percentile_peak_fallback_{int(percentile_value)}"

    return _peak_ellipse_roi(roi), "ellipse_if_empty"


def _intersection_bbox(inner: BBox, outer: BBox) -> tuple[int, int, int, int]:
    xmin = max(inner.xmin, outer.xmin)
    ymin = max(inner.ymin, outer.ymin)
    xmax = min(inner.xmax, outer.xmax)
    ymax = min(inner.ymax, outer.ymax)
    return xmin, ymin, xmax, ymax


def _random_walker_seeded_roi(roi: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    if roi.size == 0:
        return np.zeros_like(roi, dtype=np.uint8), {"stage": "empty_roi"}

    random_walker = import_module("skimage.segmentation").random_walker

    sigma = float(params.get("gaussian_sigma", 1.2))
    beta = float(params.get("beta", 130.0))
    mode = str(params.get("mode", "cg_j"))
    fg_seed_percentile = float(params.get("fg_seed_percentile", 98.5))
    support_percentile = float(params.get("support_percentile", 92.0))
    bg_seed_percentile = float(params.get("bg_seed_percentile", 35.0))
    border_width = max(1, int(params.get("bg_border_width", 2)))
    seed_dilate_size = max(1, int(params.get("seed_dilate_size", 3)))
    close_size = max(1, int(params.get("close_size", 5)))
    open_size = max(1, int(params.get("open_size", 3)))

    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = _normalize_roi(blurred)
    h, w = roi.shape

    labels = np.zeros((h, w), dtype=np.uint8)

    bg_ring = np.zeros((h, w), dtype=bool)
    bg_ring[:border_width, :] = True
    bg_ring[-border_width:, :] = True
    bg_ring[:, :border_width] = True
    bg_ring[:, -border_width:] = True
    labels[bg_ring] = 1

    bg_threshold = np.percentile(norm, bg_seed_percentile)
    low_intensity = norm <= bg_threshold
    labels[bg_ring & low_intensity] = 1

    fg_threshold = np.percentile(norm, fg_seed_percentile)
    fg_seed = norm >= fg_threshold
    peak_y, peak_x = np.unravel_index(int(np.argmax(norm)), norm.shape)
    fg_seed[peak_y, peak_x] = True
    if seed_dilate_size > 1:
        fg_seed = cv2.dilate(
            fg_seed.astype(np.uint8),
            _ellipse_kernel(seed_dilate_size),
            iterations=1,
        ) > 0
    fg_seed = fg_seed & (~bg_ring)
    labels[fg_seed] = 2

    if not np.any(labels == 2):
        labels[peak_y, peak_x] = 2
    if np.all(labels > 0):
        labels[peak_y, peak_x] = 0
        labels[peak_y, peak_x] = 2

    segmentation = random_walker(norm, labels, beta=beta, mode=mode)
    roi_mask = (segmentation == 2).astype(np.uint8) * 255

    support_threshold = np.percentile(norm, support_percentile)
    support_mask = (norm >= support_threshold).astype(np.uint8) * 255
    roi_mask = cv2.bitwise_or(roi_mask, _peak_connected_component(support_mask, (peak_x, peak_y)))

    if close_size > 1:
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, _ellipse_kernel(close_size), iterations=1)
    if open_size > 1:
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, _ellipse_kernel(open_size), iterations=1)

    roi_mask = _peak_connected_component(roi_mask, (peak_x, peak_y))
    roi_mask = _clean_roi_mask(roi_mask)

    details = {
        "stage": "random_walker_seeded",
        "gaussian_sigma": sigma,
        "beta": beta,
        "mode": mode,
        "fg_seed_percentile": fg_seed_percentile,
        "support_percentile": support_percentile,
        "bg_seed_percentile": bg_seed_percentile,
        "bg_border_width": border_width,
        "seed_dilate_size": seed_dilate_size,
        "close_size": close_size,
        "open_size": open_size,
        "peak_x": int(peak_x),
        "peak_y": int(peak_y),
        "fg_seed_count": int(np.count_nonzero(labels == 2)),
        "bg_seed_count": int(np.count_nonzero(labels == 1)),
    }
    return roi_mask, details


def full_bbox(image: np.ndarray, bbox: BBox, params: dict[str, Any]) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi_mask = np.ones((bbox.height, bbox.width), dtype=np.uint8) * 255
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(roi_mask=roi_mask, elapsed_ms=elapsed_ms, details={})


def otsu(image: np.ndarray, bbox: BBox, params: dict[str, Any]) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(_empty_roi_mask(bbox), 0.0, {"threshold_value": None})
    threshold_value, roi_mask = cv2.threshold(
        roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={"threshold_value": float(threshold_value)},
    )


def adaptive_gaussian(
    image: np.ndarray, bbox: BBox, params: dict[str, Any]
) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(_empty_roi_mask(bbox), 0.0, {"block_size": None, "c": None})
    min_side = min(roi.shape[:2])
    block_size = int(params.get("block_size", max(3, (min_side // 2) | 1)))
    if block_size % 2 == 0:
        block_size += 1
    if block_size > min_side:
        block_size = min_side if min_side % 2 == 1 else max(3, min_side - 1)
    c = int(params.get("c", -2))
    roi_mask = cv2.adaptiveThreshold(
        roi,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={"block_size": int(block_size), "c": c},
    )


def otsu_morph(image: np.ndarray, bbox: BBox, params: dict[str, Any]) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(_empty_roi_mask(bbox), 0.0, {"threshold_value": None})
    threshold_value, roi_mask = cv2.threshold(
        roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel_size = int(params.get("kernel_size", 3))
    close_iter = int(params.get("close_iter", 2))
    open_iter = int(params.get("open_iter", 1))
    kernel = _ellipse_kernel(kernel_size)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={
            "threshold_value": float(threshold_value),
            "kernel_size": kernel_size,
            "close_iter": close_iter,
            "open_iter": open_iter,
        },
    )


def watershed_distance(
    image: np.ndarray, bbox: BBox, params: dict[str, Any]
) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(_empty_roi_mask(bbox), 0.0, {"threshold_value": None})
    threshold_value, binary = cv2.threshold(
        roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    dist = ndimage.distance_transform_edt(binary > 0)
    if dist.max() <= 0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AlgorithmResult(
            roi_mask=binary,
            elapsed_ms=elapsed_ms,
            details={"threshold_value": float(threshold_value), "marker_count": 0},
        )
    peak_ratio = float(params.get("peak_ratio", 0.5))
    local_max = dist > (peak_ratio * dist.max())
    markers, marker_count = ndimage.label(local_max)
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    markers_ws = markers.astype(np.int32)
    markers_ws[binary == 0] = -1
    cv2.watershed(roi_rgb, markers_ws)
    roi_mask = np.zeros_like(binary)
    roi_mask[markers_ws > 0] = 255
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={
            "threshold_value": float(threshold_value),
            "peak_ratio": peak_ratio,
            "marker_count": int(marker_count),
        },
    )


def triangle(image: np.ndarray, bbox: BBox, params: dict[str, Any]) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(_empty_roi_mask(bbox), 0.0, {"threshold_value": None})
    try:
        threshold_triangle = import_module("skimage.filters").threshold_triangle
        threshold_value = float(threshold_triangle(roi))
        roi_mask = _binary(roi > threshold_value)
    except Exception:
        threshold_value = None
        roi_mask = _empty_roi_mask(bbox)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={"threshold_value": threshold_value},
    )


def percentile(image: np.ndarray, bbox: BBox, params: dict[str, Any]) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(_empty_roi_mask(bbox), 0.0, {"threshold_value": None})
    percentile_value = float(params.get("percentile", 95.0))
    threshold_value = float(np.percentile(roi, percentile_value))
    roi_mask = _binary(roi > threshold_value)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={"threshold_value": threshold_value, "percentile": percentile_value},
    )


def otsu_morphology_guarded_smooth(
    image: np.ndarray, bbox: BBox, params: dict[str, Any]
) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(
            _empty_roi_mask(bbox),
            0.0,
            {"stage": "empty_roi", "used_smooth_fallback": False, "used_ellipse_fill": False},
        )

    kernel_size = int(params.get("kernel_size", 7))
    close_iter = int(params.get("close_iter", 2))
    open_iter = int(params.get("open_iter", 1))
    max_coverage = float(params.get("max_coverage", 0.85))
    max_border_touch = float(params.get("max_border_touch", 0.65))
    smooth_percentile = float(params.get("smooth_percentile", 75.0))

    threshold_value, roi_mask = cv2.threshold(
        roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = _ellipse_kernel(kernel_size)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)

    coverage = _bbox_coverage(roi_mask)
    border_touch = _border_touch_fraction(roi_mask)
    stage = "otsu_morph_k7"
    used_smooth_fallback = False
    used_ellipse_fill = False

    if roi_mask.max() == 0 or coverage > max_coverage or border_touch > max_border_touch:
        roi_mask = _smooth_percentile_roi(roi, percentile_value=smooth_percentile)
        stage = "smooth_percentile_fallback"
        used_smooth_fallback = True

    if roi_mask.max() == 0:
        roi_mask = _peak_ellipse_roi(roi)
        stage = "ellipse_if_empty"
        used_ellipse_fill = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details={
            "threshold_value": float(threshold_value),
            "kernel_size": kernel_size,
            "close_iter": close_iter,
            "open_iter": open_iter,
            "max_coverage": max_coverage,
            "max_border_touch": max_border_touch,
            "smooth_percentile": smooth_percentile,
            "coverage_before_guard": coverage,
            "border_touch_before_guard": border_touch,
            "stage": stage,
            "used_smooth_fallback": used_smooth_fallback,
            "used_ellipse_fill": used_ellipse_fill,
        },
    )


def random_walker_seeded(
    image: np.ndarray, bbox: BBox, params: dict[str, Any]
) -> AlgorithmResult:
    t0 = time.perf_counter()
    roi = _crop_roi(image, bbox)
    if roi.size == 0:
        return AlgorithmResult(
            _empty_roi_mask(bbox),
            0.0,
            {"stage": "empty_roi", "used_percentile_fallback": False, "used_ellipse_fill": False},
        )

    try:
        roi_mask, details = _random_walker_seeded_roi(roi, params)
        used_percentile_fallback = False
    except Exception as exc:
        roi_mask = _smooth_percentile_roi(roi, percentile_value=float(params.get("fallback_percentile", 75.0)))
        details = {
            "stage": "percentile_fallback",
            "fallback_error_type": type(exc).__name__,
            "fallback_error_message": str(exc),
        }
        used_percentile_fallback = True

    used_ellipse_fill = False
    if roi_mask.max() == 0:
        roi_mask = _peak_ellipse_roi(roi)
        details["stage"] = "ellipse_if_empty"
        used_ellipse_fill = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    details["used_percentile_fallback"] = used_percentile_fallback
    details["used_ellipse_fill"] = used_ellipse_fill
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details=details,
    )


def grabcut_seeded_context(
    image: np.ndarray, bbox: BBox, params: dict[str, Any]
) -> AlgorithmResult:
    t0 = time.perf_counter()
    if bbox.area == 0:
        return AlgorithmResult(
            _empty_roi_mask(bbox),
            0.0,
            {"stage": "empty_roi", "used_percentile_fallback": False, "used_ellipse_fill": False},
        )

    scale_x = float(params.get("context_scale_x", 2.0))
    scale_y = float(params.get("context_scale_y", 2.0))
    pad_x = int(params.get("min_context_pad_x", 8))
    pad_y = int(params.get("min_context_pad_y", 8))
    iter_count = int(params.get("iter_count", 5))
    gaussian_sigma = float(params.get("gaussian_sigma", 1.0))
    fg_core_percentile = float(params.get("fg_core_percentile", 98.0))
    bg_ring_width = max(1, int(params.get("bg_ring_width", 3)))
    seed_dilate_size = max(1, int(params.get("seed_dilate_size", 3)))
    close_size = max(1, int(params.get("close_size", 5)))
    open_size = max(1, int(params.get("open_size", 3)))
    max_growth_ratio = float(params.get("max_growth_ratio", 4.0))
    fallback_percentile = float(params.get("fallback_percentile", 75.0))

    context_bbox = _expand_bbox(bbox, image.shape, scale_x, scale_y, pad_x, pad_y)
    context_roi = _crop_roi(image, context_bbox)
    local_x0 = bbox.xmin - context_bbox.xmin
    local_y0 = bbox.ymin - context_bbox.ymin
    local_x1 = local_x0 + bbox.width
    local_y1 = local_y0 + bbox.height
    bbox_roi = context_roi[local_y0:local_y1, local_x0:local_x1]

    if context_roi.size == 0 or bbox_roi.size == 0:
        return AlgorithmResult(
            _empty_roi_mask(bbox),
            0.0,
            {"stage": "empty_roi", "used_percentile_fallback": False, "used_ellipse_fill": False},
        )

    try:
        if gaussian_sigma > 0:
            smoothed = cv2.GaussianBlur(context_roi, (0, 0), sigmaX=gaussian_sigma, sigmaY=gaussian_sigma)
        else:
            smoothed = context_roi.copy()
        color_roi = cv2.cvtColor(smoothed, cv2.COLOR_GRAY2BGR)
        gc_mask = np.full(context_roi.shape, cv2.GC_PR_BGD, dtype=np.uint8)

        gc_mask[:bg_ring_width, :] = cv2.GC_BGD
        gc_mask[-bg_ring_width:, :] = cv2.GC_BGD
        gc_mask[:, :bg_ring_width] = cv2.GC_BGD
        gc_mask[:, -bg_ring_width:] = cv2.GC_BGD
        gc_mask[local_y0:local_y1, local_x0:local_x1] = cv2.GC_PR_FGD

        bbox_float = bbox_roi.astype(np.float32)
        threshold = float(np.percentile(bbox_float, fg_core_percentile))
        fg_seed = (bbox_float >= threshold).astype(np.uint8)
        peak_y, peak_x = np.unravel_index(int(np.argmax(bbox_float)), bbox_float.shape)
        fg_seed[peak_y, peak_x] = 1
        if seed_dilate_size > 1:
            fg_seed = cv2.dilate(fg_seed, _ellipse_kernel(seed_dilate_size), iterations=1)
        fg_seed = fg_seed > 0
        gc_mask[local_y0:local_y1, local_x0:local_x1][fg_seed] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(color_roi, gc_mask, None, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_MASK)

        context_mask = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)
        if close_size > 1:
            context_mask = cv2.morphologyEx(context_mask, cv2.MORPH_CLOSE, _ellipse_kernel(close_size), iterations=1)
        if open_size > 1:
            context_mask = cv2.morphologyEx(context_mask, cv2.MORPH_OPEN, _ellipse_kernel(open_size), iterations=1)

        context_mask = _bbox_iou_component(
            context_mask,
            (local_x0, local_y0, local_x1, local_y1),
        )

        max_area = max(1, int(round(bbox.area * max_growth_ratio)))
        if int(np.count_nonzero(context_mask)) > max_area:
            context_mask = cv2.bitwise_and(
                context_mask,
                _smooth_percentile_roi(context_roi, percentile_value=fallback_percentile),
            )
            context_mask = _bbox_iou_component(
                context_mask,
                (local_x0, local_y0, local_x1, local_y1),
            )

        context_mask = _clean_roi_mask(context_mask)
        context_mask = _bbox_iou_component(
            context_mask,
            (local_x0, local_y0, local_x1, local_y1),
        )
        roi_mask = context_mask[local_y0:local_y1, local_x0:local_x1].copy()
        details = {
            "stage": "grabcut_seeded_context",
            "context_bbox": {
                "xmin": context_bbox.xmin,
                "ymin": context_bbox.ymin,
                "xmax": context_bbox.xmax,
                "ymax": context_bbox.ymax,
            },
            "context_scale_x": scale_x,
            "context_scale_y": scale_y,
            "min_context_pad_x": pad_x,
            "min_context_pad_y": pad_y,
            "iter_count": iter_count,
            "gaussian_sigma": gaussian_sigma,
            "fg_core_percentile": fg_core_percentile,
            "bg_ring_width": bg_ring_width,
            "seed_dilate_size": seed_dilate_size,
            "close_size": close_size,
            "open_size": open_size,
            "max_growth_ratio": max_growth_ratio,
            "context_mask_area_px": int(np.count_nonzero(context_mask)),
            "bbox_roi_area_px": int(np.count_nonzero(roi_mask)),
            "component_selector": "highest_bbox_iou",
        }
        used_percentile_fallback = False
        used_ellipse_fill = False
    except Exception as exc:
        roi = _crop_roi(image, bbox)
        roi_mask, fallback_stage = _fallback_nonempty_roi(roi, fallback_percentile)
        context_mask = None
        details = {
            "stage": fallback_stage,
            "fallback_error_type": type(exc).__name__,
            "fallback_error_message": str(exc),
        }
        used_percentile_fallback = True
        used_ellipse_fill = fallback_stage == "ellipse_if_empty"

    if roi_mask.max() == 0:
        roi_mask, fallback_stage = _fallback_nonempty_roi(_crop_roi(image, bbox), fallback_percentile)
        details["stage"] = fallback_stage
        used_ellipse_fill = fallback_stage == "ellipse_if_empty"
        details["forced_nonempty_fallback"] = True
        context_mask = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    details["used_percentile_fallback"] = used_percentile_fallback
    details["used_ellipse_fill"] = used_ellipse_fill
    if context_mask is not None and context_mask.max() > 0:
        return AlgorithmResult(
            roi_mask=roi_mask,
            elapsed_ms=elapsed_ms,
            details=details,
            write_bbox=context_bbox,
            write_mask=context_mask,
        )
    return AlgorithmResult(
        roi_mask=roi_mask,
        elapsed_ms=elapsed_ms,
        details=details,
    )
