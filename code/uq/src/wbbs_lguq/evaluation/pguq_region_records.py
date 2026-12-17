"""Turn stored pixel-wise gradient UQ pixel maps into per-region scores the nine-model comparison can read.

Pixel-wise gradient UQ is implemented and unit-tested but has never appeared in a cross-method
comparison, so it is currently a claimed contribution with no comparative
evidence. This module reduces the complete pixel maps already on disk to region
scores under each supported pooling rule and writes them beside the other
methods' records, so pixel-wise gradient UQ is measured with the same region discrimination, the
same validation-fitted P95, and the same filtering rule as everything else.

Coverage is limited by what exists: complete pixel maps were only ever produced
for the two nnU-Net single-task models, at benign and malignant, on both splits.
Extending pixel-wise gradient UQ to the full nine-model grid is an inference cost, not a reporting
gap; see `pguq-status-audit.md` for the measured throughput behind that.

Run as a module:

    python -m wbbs_lguq.evaluation.pguq_region_records
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch
from tqdm import tqdm

from wbbs_lguq.evaluation.labeling import label_components
from wbbs_lguq.evaluation.pguq_pixels import PixelMapCaseRecord
from wbbs_lguq.paths import WBBS_FILTERING

FILTERING_ROOT = WBBS_FILTERING
REDUCTIONS = ("mean", "max", "sum")
DEFAULT_MODELS = ("nnunet_single", "nnunetcbam_single")


def reduce_case(path: Path, reductions: Sequence[str]) -> tuple[str, dict[str, list[float]], list[int]]:
    """Reduce one stored complete pixel map to per-region scores and areas."""
    record = PixelMapCaseRecord.from_payload(torch.load(path, map_location="cpu", weights_only=True))
    record.pixel_scores.require_complete("region aggregation")
    prediction = record.baseline_prediction_mask
    scores: dict[str, list[float]] = {name: [] for name in reductions}
    areas: list[int] = []
    if not bool(prediction.any().item()):
        return record.case_id, scores, areas
    labels, count = label_components(prediction.numpy(), connectivity=8)
    pixel_scores = record.pixel_scores.scores.numpy()
    for region_id in range(1, count + 1):
        selector = labels == region_id
        values = pixel_scores[selector]
        areas.append(int(selector.sum()))
        for name in reductions:
            if name == "mean":
                scores[name].append(float(values.mean()))
            elif name == "max":
                scores[name].append(float(values.max()))
            else:
                scores[name].append(float(values.sum()))
    return record.case_id, scores, areas


def _stored_areas(model: str, split: str, view: str, target: str) -> dict[str, list[int]] | None:
    """Region areas from the method records, used to prove region alignment."""
    path = FILTERING_ROOT / model / "methods" / split / view / target / "records.jsonl"
    if not path.is_file():
        return None
    areas: dict[str, list[int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            areas[str(record["case_id"])] = [int(region["area"]) for region in record["regions"]]
    return areas


def build_configuration(model: str, split: str, view: str, target: str) -> dict[str, object] | None:
    directory = FILTERING_ROOT / model / "pguq" / split / view / target / "cases"
    if not directory.is_dir():
        return None
    paths = sorted(directory.glob("*.pt"))
    if not paths:
        return None
    reference = _stored_areas(model, split, view, target)
    payload: dict[str, dict[str, list[float]]] = {}
    mismatched: list[str] = []
    for path in tqdm(paths, desc=f"pguq {model}:{split}:{view}:{target}", unit="map", leave=False):
        case_id, scores, areas = reduce_case(path, REDUCTIONS)
        if reference is not None:
            expected = reference.get(case_id)
            if expected is None:
                mismatched.append(f"{case_id}: absent from method records")
            elif expected != areas:
                mismatched.append(f"{case_id}: areas {areas} != method records {expected}")
        payload[case_id] = scores
    return {
        "model": model,
        "split": split,
        "view": view,
        "lesion_target": target,
        "reductions": list(REDUCTIONS),
        "case_count": len(payload),
        "alignment_reference": (
            "methods/records.jsonl region areas" if reference is not None else None
        ),
        "alignment_checked": reference is not None,
        "alignment_mismatches": mismatched,
        "scores": payload,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--views", nargs="+", default=["anterior", "posterior"])
    parser.add_argument("--targets", nargs="+", default=["benign", "malignant"])
    args = parser.parse_args(argv)

    total_mismatches = 0
    unchecked = 0
    written = 0
    for model in args.models:
        for split in args.splits:
            for view in args.views:
                for target in args.targets:
                    payload = build_configuration(model, split, view, target)
                    if payload is None:
                        print(f"SKIP {model}/{split}/{view}/{target}: no stored pixel maps", flush=True)
                        continue
                    directory = FILTERING_ROOT / model / "methods" / split / view / target
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "pguq_scores.json").write_text(
                        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
                    )
                    written += 1
                    mismatches = len(payload["alignment_mismatches"])  # type: ignore[arg-type]
                    total_mismatches += mismatches
                    if not payload["alignment_checked"]:
                        status = "UNCHECKED"
                        unchecked += 1
                    elif mismatches == 0:
                        status = "ALIGNED"
                    else:
                        status = f"MISALIGNED({mismatches})"
                    print(
                        f"{status} {model}/{split}/{view}/{target} cases={payload['case_count']}",
                        flush=True,
                    )
    print(
        f"wrote {written} configurations, {total_mismatches} alignment mismatches, "
        f"{unchecked} unchecked because the method records were absent",
        flush=True,
    )
    if total_mismatches or unchecked:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
