from __future__ import annotations

import cv2
import numpy as np

from src.datasets.bbox import BBox


def compute_component_count(roi_mask: np.ndarray) -> int:
    n, _ = cv2.connectedComponents(roi_mask.astype(np.uint8))
    return max(0, int(n - 1))


def compute_bbox_coverage(roi_mask: np.ndarray, bbox: BBox) -> float:
    if bbox.area == 0:
        return 0.0
    return float(np.count_nonzero(roi_mask)) / float(bbox.area)


def compute_border_touch_fraction(roi_mask: np.ndarray) -> float:
    if roi_mask.size == 0:
        return 0.0
    binary = roi_mask > 0
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    return float(np.mean(border))
