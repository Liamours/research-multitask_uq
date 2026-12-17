from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.datasets.bbox import BBox


def place_roi_mask(full_shape: tuple[int, int], bbox: BBox, roi_mask: np.ndarray) -> np.ndarray:
    mask = np.zeros(full_shape, dtype=np.uint8)
    mask[bbox.ymin : bbox.ymax, bbox.xmin : bbox.xmax] = roi_mask
    return mask


def apply_label_value(mask: np.ndarray, value: int) -> np.ndarray:
    return (mask > 0).astype(np.uint8) * int(value)


def apply_label_map(mask: np.ndarray, bbox_label: str, label_map: dict[str, Any]) -> np.ndarray:
    normalized = bbox_label.strip().lower()
    for key, value in label_map.items():
        if str(key).strip().lower() == normalized:
            return apply_label_value(mask, int(value))
    raise KeyError(f"Missing label mapping for bbox label: {bbox_label}")


def colorize_mask(mask: np.ndarray, color_map: dict[str, Any]) -> np.ndarray:
    output = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for key, color in color_map.items():
        try:
            label_value = int(key)
        except ValueError:
            continue
        output[mask == label_value] = tuple(int(channel) for channel in color)
    return output


def write_image(path: str, image: np.ndarray) -> None:
    ok = cv2.imwrite(path, image)
    if not ok:
        raise OSError(f"Cannot write image: {path}")


def read_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image
