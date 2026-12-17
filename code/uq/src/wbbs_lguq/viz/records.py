"""Reading the stored per-region records that the figure scripts plot.

The records are written by the uq lane under
`output/wbbs_filtering/<model>/methods/<split>/<view>/<lesion class>/records.jsonl`, one JSON object
per case, each holding a `regions` list. Only regions carrying both an `lguq` score and a
`mean_feature` vector are scorable; the rest are skipped.

This module exists because three figure scripts each carried their own reader and the three had
drifted apart. Two returned the same data under different key names, `true_positive` against
`is_true_positive`, and one of them alone collected region areas. The third read the reference
percentile out of a stored calibration file rather than computing it, which is a different quantity
with a different failure mode and is kept here as a separate function rather than folded in.

All 47,886 scorable regions across the 72 record files carry an `area` key, checked before this
module replaced the readers, so reading it is not optional-guarded.
"""
from __future__ import annotations

import json
from typing import TypedDict

import numpy as np

from wbbs_lguq.paths import WBBS_FILTERING

__all__ = [
    "RegionRecords",
    "load_regions",
    "reference_p95",
    "stored_reference_p95",
    "records_path",
    "fit_min_pixels_threshold",
]


class RegionRecords(TypedDict):
    features: np.ndarray      # (n regions, feature dimension) decoder features
    scores: np.ndarray        # (n regions,) raw local gradient UQ scores
    is_true_positive: np.ndarray   # (n regions,) bool, region overlaps the reference mask
    areas: np.ndarray         # (n regions,) region area in pixels


def records_path(model_name: str, split: str, view: str, lesion_class: str):
    return WBBS_FILTERING / model_name / "methods" / split / view / lesion_class / "records.jsonl"


def load_regions(model_name: str, split: str, view: str,
                 lesion_class: str) -> RegionRecords | None:
    """Every scorable region for one model and condition, or None when there are none.

    None covers both a missing file and a file holding no scorable region, because a caller plotting
    one panel per condition treats the two the same way: skip the panel.
    """
    path = records_path(model_name, split, view, lesion_class)
    if not path.is_file():
        return None

    features, scores, is_true_positive, areas = [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        for region in json.loads(line).get("regions") or []:
            if "lguq" not in region or "mean_feature" not in region:
                continue
            features.append(region["mean_feature"])
            scores.append(float(region["lguq"]))
            is_true_positive.append(int(region.get("ground_truth_overlap_pixels", 0)) > 0)
            areas.append(int(region["area"]))

    if not scores:
        return None
    return RegionRecords(
        features=np.asarray(features, dtype=np.float64),
        scores=np.asarray(scores, dtype=np.float64),
        is_true_positive=np.asarray(is_true_positive, dtype=bool),
        areas=np.asarray(areas, dtype=np.int64),
    )


def reference_p95(model_name: str, view: str, lesion_class: str,
                  minimum_regions: int = 5) -> float | None:
    """95th percentile of validation true-positive scores, the normaliser local gradient UQ filtering uses.

    Computed from the validation records rather than read from a stored file, so it follows whatever
    those records currently hold. Returns None when validation has fewer than `minimum_regions` true
    positives, since a percentile over a handful of regions is not a usable threshold.

    Validation is the calibration split, so any number normalised by this is in-sample with respect
    to validation and must not be presented beside a test number as if the two were comparable. See
    the split policy in `context/general/session-coordination.md`.
    """
    validation = load_regions(model_name, "val", view, lesion_class)
    if validation is None:
        return None
    positives = validation["scores"][validation["is_true_positive"]]
    if positives.size < minimum_regions:
        return None
    return float(np.percentile(positives, 95))


def fit_min_pixels_threshold(model_name: str, view: str, lesion_class: str,
                             minimum_regions: int = 5) -> int | None:
    """Smallest validation true-positive region area, a ``min_pixels`` cutoff for
    ``postprocess.cleanup.remove_small_components`` that by construction never discards a
    validation true positive: that function only drops components with area strictly less than
    the cutoff, so a component exactly at the observed minimum survives.

    Returns None when validation has fewer than `minimum_regions` true positives, since a single
    outlier would otherwise set the cutoff. Same in-sample-to-validation caveat as `reference_p95`.
    """
    validation = load_regions(model_name, "val", view, lesion_class)
    if validation is None:
        return None
    positive_areas = validation["areas"][validation["is_true_positive"]]
    if positive_areas.size < minimum_regions:
        return None
    return int(positive_areas.min())


def stored_reference_p95(model_name: str, view: str, lesion_target: str) -> float:
    """The percentile recorded by the local gradient UQ filtering run, read from its `calibration.json`.

    A different quantity from `reference_p95` above: it comes from the `lguq/val/` tree written
    during filtering rather than from the `methods/` records, and it raises rather than returning
    None when the file is absent, because a caller asking for the stored value has no fallback.
    """
    path = WBBS_FILTERING / model_name / "lguq" / "val" / view / lesion_target / "calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))["reference_p95"]
