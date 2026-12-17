from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def largest_component(mask: np.ndarray) -> np.ndarray:
    if mask.max() == 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == largest) * 255).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    if mask.max() == 0:
        return mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def smooth_blob(mask: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    if mask.max() == 0 or kernel_size <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def to_blob(mask: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    params = params or {}
    kernel_size = int(params.get("kernel_size", 7))
    mask = largest_component(mask)
    mask = fill_holes(mask)
    mask = smooth_blob(mask, kernel_size=kernel_size)
    return mask
