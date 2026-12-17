"""Fair held-out A1 comparison of validation-frozen LGUQ and PGUQ filtering."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


from wbbs_lguq.evaluation.pguq_pixels import PixelMapCaseRecord  # noqa: E402
from wbbs_lguq.evaluation.significance import benjamini_hochberg, paired_mean_inference  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import WBBSCaseRecord  # noqa: E402
from wbbs_lguq.pguq import PGUQPixelCalibration, filter_complete_pguq_pixels_with_calibration  # noqa: E402
from wbbs_lguq.paths import WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


MODEL = "nnunet_single"
CONFIGURATIONS = tuple(
    (view, target) for view in ("anterior", "posterior") for target in ("benign", "malignant")
)
METRICS = ("dice", "sensitivity", "specificity", "false_positive_regions")
EXPECTED_TEST_CASES = 293


def _read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected an object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    try:
        values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid JSONL: {path}") from error
    if not all(isinstance(value, dict) for value in values):
        raise RuntimeError(f"Invalid object in JSONL: {path}")
    return values


def _metrics(height: int, width: int, ground_truth_pixels: int, regions: list[dict[str, object]]) -> dict[str, float]:
    prediction_pixels = sum(int(region["area"]) for region in regions)
    intersection_pixels = sum(int(region["ground_truth_overlap_pixels"]) for region in regions)
    false_positive_regions = sum(int(region["ground_truth_overlap_pixels"]) == 0 for region in regions)
    return _metrics_from_counts(
        height, width, ground_truth_pixels, prediction_pixels, intersection_pixels, false_positive_regions
    )


def _metrics_from_counts(
    height: int,
    width: int,
    ground_truth_pixels: int,
    prediction_pixels: int,
    intersection_pixels: int,
    false_positive_regions: int,
) -> dict[str, float]:
    denominator = prediction_pixels + ground_truth_pixels
    dice = 1.0 if denominator == 0 else 2.0 * intersection_pixels / denominator
    sensitivity = 1.0 if ground_truth_pixels == 0 else intersection_pixels / ground_truth_pixels
    negatives = height * width - ground_truth_pixels
    false_positive_pixels = prediction_pixels - intersection_pixels
    specificity = 1.0 if negatives == 0 else (negatives - false_positive_pixels) / negatives
    return {
        "dice": dice,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "false_positive_regions": float(false_positive_regions),
    }


def _load_lguq(root: Path) -> tuple[dict[str, WBBSCaseRecord], dict[str, dict[str, dict[str, float]]]]:
    records = {
        record.case_id: record
        for record in (WBBSCaseRecord.from_dict(value) for value in _read_jsonl(root / "records.jsonl"))
    }
    filtered = {str(value["case_id"]): value for value in _read_jsonl(root / "filtered_records.jsonl")}
    if len(records) != EXPECTED_TEST_CASES or set(records) != set(filtered):
        raise RuntimeError(f"Incomplete or inconsistent LGUQ case records: {root}")
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for case_id, record in records.items():
        result = filtered[case_id]
        regions = result.get("regions")
        if not isinstance(regions, list):
            raise RuntimeError(f"Invalid LGUQ filtering record: {case_id}")
        baseline = [
            {"area": region.area, "ground_truth_overlap_pixels": region.ground_truth_overlap_pixels}
            for region in record.regions
        ]
        kept = [
            {"area": int(region["area"]), "ground_truth_overlap_pixels": int(region["ground_truth_overlap_pixels"])}
            for region in regions
            if bool(region["kept"])
        ]
        metrics[case_id] = {
            "before": _metrics(record.height, record.width, record.ground_truth_pixels, baseline),
            "after": _metrics(record.height, record.width, record.ground_truth_pixels, kept),
        }
    return records, metrics


def _load_pguq(root: Path) -> tuple[dict[str, PixelMapCaseRecord], dict[str, dict[str, dict[str, float]]]]:
    paths = sorted((root / "cases").glob("*.pt"))
    if len(paths) != EXPECTED_TEST_CASES:
        raise RuntimeError(f"Expected {EXPECTED_TEST_CASES} complete PGUQ maps, found {len(paths)}: {root}")
    records: dict[str, PixelMapCaseRecord] = {}
    for path in tqdm(paths, desc=f"Verify {root.parent.parent.name}:{root.parent.name}", unit="map"):
        try:
            record = PixelMapCaseRecord.from_payload(torch.load(path, map_location="cpu", weights_only=True))
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Invalid PGUQ map: {path}") from error
        record.pixel_scores.require_complete("fair LGUQ/PGUQ comparison")
        if record.case_id in records:
            raise RuntimeError(f"Duplicate PGUQ case ID: {record.case_id}")
        records[record.case_id] = record
    filtered = {str(value["case_id"]): value for value in _read_jsonl(root / "filtered_records.jsonl")}
    if set(records) != set(filtered):
        raise RuntimeError(f"Incomplete or inconsistent PGUQ filtering records: {root}")
    calibration = PGUQPixelCalibration(**_read_json(root.parents[2] / "val" / root.parent.name / root.name / "calibration.json"))
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for case_id, record in records.items():
        filtering = filter_complete_pguq_pixels_with_calibration(record.pixel_scores, record.scored_mask, calibration)
        before_mask = record.baseline_prediction_mask
        after_mask = filtering.filtered_mask
        target = record.ground_truth_mask
        result = filtered[case_id]
        metrics[case_id] = {
            "before": _metrics_from_counts(
                *before_mask.shape,
                int(target.sum().item()),
                int(before_mask.sum().item()),
                int((before_mask & target).sum().item()),
                int(result["before"]["false_positive_regions"]),  # type: ignore[index]
            ),
            "after": _metrics_from_counts(
                *after_mask.shape,
                int(target.sum().item()),
                int(after_mask.sum().item()),
                int((after_mask & target).sum().item()),
                int(result["after"]["false_positive_regions"]),  # type: ignore[index]
            ),
        }
    return records, metrics


def _verify_identical_baseline(
    lguq_records: dict[str, WBBSCaseRecord], pguq_records: dict[str, PixelMapCaseRecord]
) -> None:
    if set(lguq_records) != set(pguq_records):
        raise RuntimeError("LGUQ and PGUQ do not cover identical held-out case IDs.")
    for case_id, lguq in lguq_records.items():
        pguq = pguq_records[case_id]
        prediction_pixels = sum(region.area for region in lguq.regions)
        overlap_pixels = sum(region.ground_truth_overlap_pixels for region in lguq.regions)
        if (
            tuple(pguq.baseline_prediction_mask.shape) != (lguq.height, lguq.width)
            or int(pguq.baseline_prediction_mask.sum().item()) != prediction_pixels
            or int(pguq.ground_truth_mask.sum().item()) != lguq.ground_truth_pixels
            or int((pguq.baseline_prediction_mask & pguq.ground_truth_mask).sum().item()) != overlap_pixels
        ):
            raise RuntimeError(f"Baseline prediction mismatch between LGUQ and PGUQ: {case_id}")


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def main() -> None:
    model_root = WBBS_FILTERING / MODEL
    output = model_root / "comparison" / "lguq_vs_pguq" / "test"
    output.mkdir(parents=True, exist_ok=True)
    performance_rows: list[dict[str, object]] = []
    inference_rows: list[dict[str, object]] = []
    for configuration_index, (view, target) in enumerate(CONFIGURATIONS):
        lguq_root = model_root / "lguq" / "test" / view / target
        pguq_root = model_root / "pguq" / "test" / view / target
        lguq_records, lguq_metrics = _load_lguq(lguq_root)
        pguq_records, pguq_metrics = _load_pguq(pguq_root)
        _verify_identical_baseline(lguq_records, pguq_records)
        for metric_index, metric in enumerate(METRICS):
            baseline = [lguq_metrics[case_id]["before"][metric] for case_id in sorted(lguq_records)]
            lguq_after = [lguq_metrics[case_id]["after"][metric] for case_id in sorted(lguq_records)]
            pguq_after = [pguq_metrics[case_id]["after"][metric] for case_id in sorted(lguq_records)]
            if not np.allclose(baseline, [pguq_metrics[case_id]["before"][metric] for case_id in sorted(lguq_records)], rtol=0.0, atol=1e-12):
                raise RuntimeError(f"Baseline metric mismatch between methods: {view}/{target}/{metric}")
            result = paired_mean_inference(
                np.asarray(lguq_after),
                np.asarray(pguq_after),
                permutations=20_000,
                bootstrap_resamples=10_000,
                seed=100_000 * configuration_index + metric_index,
            )
            inference_rows.append(
                {
                    "view": view,
                    "lesion_target": target,
                    "metric": metric,
                    "direction": "PGUQ after minus LGUQ after",
                    **result.__dict__,
                }
            )
            if metric == "dice":
                performance_rows.append(
                    {
                        "view": view,
                        "lesion_target": target,
                        "case_count": EXPECTED_TEST_CASES,
                        "baseline_dice": _mean(baseline),
                        "lguq_dice_after": _mean(lguq_after),
                        "pguq_dice_after": _mean(pguq_after),
                        "lguq_dice_change": _mean(lguq_after) - _mean(baseline),
                        "pguq_dice_change": _mean(pguq_after) - _mean(baseline),
                    }
                )
    q_values = benjamini_hochberg(np.asarray([row["permutation_p_value_two_sided"] for row in inference_rows], dtype=np.float64))
    for row, q_value in zip(inference_rows, q_values, strict=True):
        row["permutation_p_value_fdr_bh"] = float(q_value)

    with (output / "performance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(performance_rows[0]))
        writer.writeheader()
        writer.writerows(performance_rows)
    payload = {
        "model": MODEL,
        "split": "test",
        "case_count_per_configuration": EXPECTED_TEST_CASES,
        "baseline_verification": "Exact case IDs, shapes, prediction-pixel counts, ground-truth-pixel counts, and overlap-pixel counts matched.",
        "calibration": "Each method used its own validation-only true-positive P95 reference and frozen threshold 1.0.",
        "method_comparison": "Paired case-level PGUQ-after minus LGUQ-after; two-sided sign-flip permutation test and 95% bootstrap CI.",
        "multiple_testing": f"Benjamini-Hochberg FDR across {len(inference_rows)} tests.",
        "performance": performance_rows,
        "inference": inference_rows,
    }
    (output / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# Fair A1 lesion-only LGUQ vs PGUQ held-out comparison",
        "",
        "Verified equal baseline coverage and prediction/ground-truth overlap counts for every one of the 293 cases per configuration.",
        "Each method used its own validation-only true-positive P95 reference and the frozen threshold 1.0.",
        "",
        "| View / target | Baseline Dice | After LGUQ | After PGUQ | LGUQ Δ | PGUQ Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in performance_rows:
        lines.append(
            f"| {row['view']} / {row['lesion_target']} | {row['baseline_dice']:.4f} | "
            f"{row['lguq_dice_after']:.4f} | {row['pguq_dice_after']:.4f} | "
            f"{row['lguq_dice_change']:+.4f} | {row['pguq_dice_change']:+.4f} |"
        )
    lines.extend(("", "| View / target | Metric | PGUQ − LGUQ | 95% CI | FDR q |", "| --- | --- | ---: | ---: | ---: |"))
    for row in inference_rows:
        lines.append(
            f"| {row['view']} / {row['lesion_target']} | {row['metric']} | {float(row['mean_change']):+.6f} | "
            f"[{float(row['bootstrap_ci_low']):+.6f}, {float(row['bootstrap_ci_high']):+.6f}] | "
            f"{float(row['permutation_p_value_fdr_bh']):.4f} |"
        )
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(output)


if __name__ == "__main__":
    main()
