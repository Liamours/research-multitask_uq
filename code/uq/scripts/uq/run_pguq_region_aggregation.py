"""PGUQ region aggregation from stored pixel maps, and the pooling-rule sweep.

`wbbs-filtering-evaluation-protocol.md` specifies PGUQ with mean pixel-to-region
aggregation, but every executed PGUQ run recorded per-pixel filtering instead,
so the region arm the protocol defines has never been evaluated on a trained
model. `PixelGradientsUQ.aggregate_regions_from_pixel_scores` supplies the
reduction and is unit-tested; this script applies it to the stored maps.

Aggregation is also the axis several published benchmarks identify as more
consequential than the choice of uncertainty measure, so every reduction the
package supports is swept rather than only the protocol default.

Reads stored pixel maps. No inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


from wbbs_lguq.evaluation.comparison import (  # noqa: E402
    CaseRegions,
    evaluate_keep,
    lesion_precision_recall_f1,
    threshold_keep,
    validation_reference_p95,
)
from wbbs_lguq.evaluation.discrimination import region_discrimination  # noqa: E402
from wbbs_lguq.evaluation.pguq_pixels import PixelMapCaseRecord  # noqa: E402
from wbbs_lguq.evaluation.significance import benjamini_hochberg, paired_mean_inference  # noqa: E402
from wbbs_lguq.postprocess.regions import label_components_2d  # noqa: E402
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "pguq_region_aggregation"
REDUCTIONS = ("mean", "max", "sum")
MODEL_LABELS = {"nnunet_single": "single-task", "nnunetcbam_single": "single-task + CBAM"}


def _aggregate_case(path: Path, reductions: tuple[str, ...]) -> CaseRegions | None:
    """Reduce one stored complete pixel map to per-region scores."""
    record = PixelMapCaseRecord.from_payload(torch.load(path, map_location="cpu", weights_only=True))
    record.pixel_scores.require_complete("region aggregation")
    prediction = record.baseline_prediction_mask
    if not bool(prediction.any().item()):
        return CaseRegions(
            case_id=record.case_id,
            height=int(prediction.shape[0]),
            width=int(prediction.shape[1]),
            ground_truth_pixels=int(record.ground_truth_mask.sum().item()),
            areas=[],
            overlap_totals=[],
            scores={name: [] for name in reductions},
            ground_truth_ids=[],
            overlaps=[],
        )
    truth = record.ground_truth_mask
    labels, count = label_components_2d(prediction, connectivity=8)
    truth_labels, truth_count = label_components_2d(truth, connectivity=8)
    pixel_scores = record.pixel_scores.scores
    scores: dict[str, list[float]] = {name: [] for name in reductions}
    areas: list[int] = []
    overlap_totals: list[int] = []
    overlaps: list[tuple[int, int, int]] = []
    for region_id in range(1, count + 1):
        selector = labels == region_id
        values = pixel_scores[selector]
        for name in reductions:
            if name == "mean":
                scores[name].append(float(values.mean().item()))
            elif name == "max":
                scores[name].append(float(values.max().item()))
            else:
                scores[name].append(float(values.sum().item()))
        areas.append(int(selector.sum().item()))
        overlapping = truth_labels[selector & truth]
        overlap_totals.append(int(overlapping.numel()))
        if overlapping.numel():
            unique, counts = torch.unique(overlapping, return_counts=True)
            for truth_id, overlap in zip(unique.tolist(), counts.tolist()):
                overlaps.append((region_id, int(truth_id), int(overlap)))
    return CaseRegions(
        case_id=record.case_id,
        height=int(prediction.shape[0]),
        width=int(prediction.shape[1]),
        ground_truth_pixels=int(truth.sum().item()),
        areas=areas,
        overlap_totals=overlap_totals,
        scores=scores,
        ground_truth_ids=list(range(1, truth_count + 1)),
        overlaps=overlaps,
    )


def _load_split(model: str, split: str, view: str, target: str, reductions: tuple[str, ...]):
    directory = FILTERING_ROOT / model / "pguq" / split / view / target / "cases"
    if not directory.is_dir():
        return None
    paths = sorted(directory.glob("*.pt"))
    if not paths:
        return None
    cases = []
    for path in tqdm(paths, desc=f"{model}:{split}:{view}:{target}", unit="map", leave=False):
        case = _aggregate_case(path, reductions)
        if case is not None:
            cases.append(case)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", default=["nnunet_single", "nnunetcbam_single"]
    )
    parser.add_argument("--views", nargs="+", default=["anterior", "posterior"])
    parser.add_argument("--targets", nargs="+", default=["benign", "malignant"])
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    rows: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    index = 0
    for model in args.models:
        for view in args.views:
            for target in args.targets:
                validation = _load_split(model, "val", view, target, REDUCTIONS)
                test = _load_split(model, "test", view, target, REDUCTIONS)
                if validation is None or test is None:
                    skipped.append(
                        {
                            "model": model,
                            "view": view,
                            "lesion_target": target,
                            "reason": "no stored PGUQ pixel maps for this configuration",
                        }
                    )
                    continue
                for reduction_index, reduction in enumerate(REDUCTIONS):
                    reference_p95 = validation_reference_p95(validation, reduction)
                    if reference_p95 is None:
                        skipped.append(
                            {
                                "model": model,
                                "view": view,
                                "lesion_target": target,
                                "reduction": reduction,
                                "reason": "validation has no true-positive predicted regions",
                            }
                        )
                        continue
                    outcome = evaluate_keep(test, threshold_keep(test, reduction, reference_p95))
                    scores = [value for case in test for value in case.scores[reduction]]
                    labels = [value > 0 for case in test for value in case.overlap_totals]
                    try:
                        discrimination = region_discrimination(scores, labels)
                    except ValueError:
                        discrimination = None
                    lesion_bearing = outcome.lesion_bearing
                    overall = paired_mean_inference(
                        outcome.dice_before,
                        outcome.dice_after,
                        permutations=args.permutations,
                        bootstrap_resamples=args.bootstrap_resamples,
                        seed=1_000 * index + reduction_index,
                    )
                    positive = (
                        paired_mean_inference(
                            outcome.dice_before[lesion_bearing],
                            outcome.dice_after[lesion_bearing],
                            permutations=args.permutations,
                            bootstrap_resamples=args.bootstrap_resamples,
                            seed=900_000 + 1_000 * index + reduction_index,
                        )
                        if lesion_bearing.any()
                        else None
                    )
                    precision_after, recall_after, f1_after = lesion_precision_recall_f1(
                        outcome.lesion_counts_after
                    )
                    _, _, f1_before = lesion_precision_recall_f1(outcome.lesion_counts_before)
                    rows.append(
                        {
                            "model": model,
                            "model_label": MODEL_LABELS.get(model, model),
                            "view": view,
                            "lesion_target": target,
                            "reduction": reduction,
                            "case_count": len(test),
                            "reference_p95": reference_p95,
                            "region_auc": None if discrimination is None else discrimination.roc_auc,
                            "region_fpr95": None
                            if discrimination is None
                            else discrimination.fpr_at_95_tpr,
                            "dice_before": float(outcome.dice_before.mean()),
                            "dice_after": float(outcome.dice_after.mean()),
                            "dice_change": overall.mean_change,
                            "dice_change_lesion_bearing": None
                            if positive is None
                            else positive.mean_change,
                            "dice_p_value_lesion_bearing": None
                            if positive is None
                            else positive.permutation_p_value_two_sided,
                            "lesion_free_cleared_before": outcome.cleared_negatives_before,
                            "lesion_free_cleared_after": outcome.cleared_negatives_after,
                            "lesion_free_cases": outcome.negative_cases,
                            "lesion_f1_before": f1_before,
                            "lesion_f1_after": f1_after,
                            "lesion_precision_after": precision_after,
                            "lesion_recall_after": recall_after,
                            "regions_removed": outcome.regions_removed,
                        }
                    )
                index += 1

    if not rows:
        raise RuntimeError("No configuration produced a region-aggregation row.")
    present = [row for row in rows if row["dice_p_value_lesion_bearing"] is not None]
    adjusted = benjamini_hochberg(
        np.asarray([row["dice_p_value_lesion_bearing"] for row in present], dtype=np.float64)
    )
    for row in rows:
        row["dice_p_value_lesion_bearing_fdr_bh"] = None
    for row, q_value in zip(present, adjusted, strict=True):
        row["dice_p_value_lesion_bearing_fdr_bh"] = float(q_value)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "pguq_region_aggregation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_ROOT / "skipped.json").write_text(
        json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        "# PGUQ region aggregation on the held-out test split",
        "",
        "Per-region scores reduced from complete stored PGUQ pixel maps, then calibrated at the",
        "P95 of the validation true-positive regions and filtered at the frozen threshold of 1.0.",
        "`mean` is the reduction the evaluation protocol specifies; `max` and `sum` sweep the",
        "pooling rule, which published benchmarks identify as a consequential choice.",
        "",
        "| Model | View | Target | Reduction | AUC | FPR95 | dDice overall | dDice lesion-bearing | FDR q | Lesion F1 | Removed |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        auc = "n/a" if row["region_auc"] is None else f"{row['region_auc']:.4f}"
        fpr = "n/a" if row["region_fpr95"] is None else f"{row['region_fpr95']:.4f}"
        positive = (
            "n/a"
            if row["dice_change_lesion_bearing"] is None
            else f"{row['dice_change_lesion_bearing']:+.5f}"
        )
        q_value = (
            "n/a"
            if row["dice_p_value_lesion_bearing_fdr_bh"] is None
            else f"{row['dice_p_value_lesion_bearing_fdr_bh']:.4f}"
        )
        lines.append(
            f"| {row['model_label']} | {row['view']} | {row['lesion_target']} | {row['reduction']} | "
            f"{auc} | {fpr} | {row['dice_change']:+.5f} | {positive} | {q_value} | "
            f"{row['lesion_f1_before']:.4f} -> {row['lesion_f1_after']:.4f} | {row['regions_removed']} |"
        )
    if skipped:
        lines.extend(("", "## Skipped", ""))
        for entry in skipped:
            reduction = f" / {entry['reduction']}" if "reduction" in entry else ""
            lines.append(
                f"- {entry['model']} / {entry['view']} / {entry['lesion_target']}{reduction}: {entry['reason']}"
            )
    (OUTPUT_ROOT / "pguq_region_aggregation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
