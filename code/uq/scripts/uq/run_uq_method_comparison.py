"""Per-method filtering results on the held-out test split.

Every method is calibrated identically, by the P95 of its own validation
true-positive region scores at the frozen threshold of 1.0, so the score is the
only thing that differs between rows.

Dice change is reported three ways, because the overall figure mixes two
different effects. On lesion-free case-units Dice jumps from 0.0 to 1.0 the
moment filtering removes the last predicted region, which is a false-positive
clearance event rather than a change in segmentation quality. Overall,
lesion-bearing, and lesion-free effects are therefore reported separately, and
the lesion-free effect is additionally reported as a clearance count.

Reads stored records only. No inference.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from tqdm import tqdm


from wbbs_lguq.evaluation.comparison import (  # noqa: E402
    METHOD_LABELS,
    METHODS,
    MODEL_LABELS,
    MODEL_NAMES,
    evaluate_keep,
    flatten_scores,
    iter_configurations,
    lesion_precision_recall_f1,
    load_configuration,
    threshold_keep,
    validation_reference_p95,
)
from wbbs_lguq.evaluation.discrimination import region_discrimination  # noqa: E402
from wbbs_lguq.evaluation.significance import benjamini_hochberg, paired_mean_inference  # noqa: E402
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "uq_method_comparison"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    rows: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []

    for index, (model, view, target) in enumerate(
        tqdm(iter_configurations(args.models), desc="configurations", unit="cfg")
    ):
        validation = load_configuration(FILTERING_ROOT, model, "val", view, target)
        test = load_configuration(FILTERING_ROOT, model, "test", view, target)
        if validation is None or test is None:
            skipped.append(
                {"model": model, "view": view, "lesion_target": target, "reason": "missing baseline records"}
            )
            continue

        for method_index, method in enumerate(METHODS):
            test_scores, test_labels = flatten_scores(test, method)
            if not test_scores:
                reason = (
                    "model predicted zero regions on the test split"
                    if all(not case.areas for case in test)
                    else "method scores unavailable for this configuration"
                )
                skipped.append(
                    {"model": model, "view": view, "lesion_target": target, "method": method, "reason": reason}
                )
                continue
            try:
                reference_p95 = validation_reference_p95(validation, method)
            except ValueError as error:
                skipped.append(
                    {
                        "model": model,
                        "view": view,
                        "lesion_target": target,
                        "method": method,
                        "reason": f"calibration failed: {error}",
                    }
                )
                continue
            if reference_p95 is None:
                skipped.append(
                    {
                        "model": model,
                        "view": view,
                        "lesion_target": target,
                        "method": method,
                        "reason": "validation has no true-positive predicted regions",
                    }
                )
                continue

            outcome = evaluate_keep(test, threshold_keep(test, method, reference_p95))
            try:
                discrimination = region_discrimination(test_scores, test_labels)
            except ValueError as error:
                discrimination = None
                skipped.append(
                    {
                        "model": model,
                        "view": view,
                        "lesion_target": target,
                        "method": method,
                        "reason": f"discrimination unavailable: {error}",
                    }
                )

            lesion_bearing = outcome.lesion_bearing
            overall = paired_mean_inference(
                outcome.dice_before,
                outcome.dice_after,
                permutations=args.permutations,
                bootstrap_resamples=args.bootstrap_resamples,
                seed=1_000 * index + method_index,
            )
            if lesion_bearing.any():
                positive = paired_mean_inference(
                    outcome.dice_before[lesion_bearing],
                    outcome.dice_after[lesion_bearing],
                    permutations=args.permutations,
                    bootstrap_resamples=args.bootstrap_resamples,
                    seed=500_000 + 1_000 * index + method_index,
                )
            else:
                positive = None

            precision_before, recall_before, f1_before = lesion_precision_recall_f1(
                outcome.lesion_counts_before
            )
            precision_after, recall_after, f1_after = lesion_precision_recall_f1(
                outcome.lesion_counts_after
            )
            negatives = outcome.negative_cases
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "view": view,
                    "lesion_target": target,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "case_count": len(test),
                    "lesion_bearing_cases": int(lesion_bearing.sum()),
                    "lesion_free_cases": negatives,
                    "reference_p95": reference_p95,
                    "region_auc": None if discrimination is None else discrimination.roc_auc,
                    "region_fpr95": None if discrimination is None else discrimination.fpr_at_95_tpr,
                    "test_true_positive_regions": None
                    if discrimination is None
                    else discrimination.true_positive_regions,
                    "test_false_positive_regions": None
                    if discrimination is None
                    else discrimination.false_positive_regions,
                    "dice_before": float(outcome.dice_before.mean()),
                    "dice_after": float(outcome.dice_after.mean()),
                    "dice_change": overall.mean_change,
                    "dice_ci_low": overall.bootstrap_ci_low,
                    "dice_ci_high": overall.bootstrap_ci_high,
                    "dice_p_value": overall.permutation_p_value_two_sided,
                    "dice_change_lesion_bearing": None
                    if positive is None
                    else positive.mean_change,
                    "dice_ci_low_lesion_bearing": None
                    if positive is None
                    else positive.bootstrap_ci_low,
                    "dice_ci_high_lesion_bearing": None
                    if positive is None
                    else positive.bootstrap_ci_high,
                    "dice_p_value_lesion_bearing": None
                    if positive is None
                    else positive.permutation_p_value_two_sided,
                    "dice_before_lesion_bearing": float(outcome.dice_before[lesion_bearing].mean())
                    if lesion_bearing.any()
                    else None,
                    "dice_after_lesion_bearing": float(outcome.dice_after[lesion_bearing].mean())
                    if lesion_bearing.any()
                    else None,
                    "lesion_free_cleared_before": outcome.cleared_negatives_before,
                    "lesion_free_cleared_after": outcome.cleared_negatives_after,
                    "lesion_free_clearance_rate_before": (
                        outcome.cleared_negatives_before / negatives if negatives else None
                    ),
                    "lesion_free_clearance_rate_after": (
                        outcome.cleared_negatives_after / negatives if negatives else None
                    ),
                    "dice_change_from_lesion_free": float(
                        (outcome.dice_after[~lesion_bearing] - outcome.dice_before[~lesion_bearing]).sum()
                        / len(test)
                    )
                    if negatives
                    else 0.0,
                    "sensitivity_before": float(outcome.sensitivity_before.mean()),
                    "sensitivity_after": float(outcome.sensitivity_after.mean()),
                    "specificity_before": float(outcome.specificity_before.mean()),
                    "specificity_after": float(outcome.specificity_after.mean()),
                    "fp_regions_per_case_before": float(outcome.false_positive_regions_before.mean()),
                    "fp_regions_per_case_after": float(outcome.false_positive_regions_after.mean()),
                    "lesion_precision_before": precision_before,
                    "lesion_precision_after": precision_after,
                    "lesion_recall_before": recall_before,
                    "lesion_recall_after": recall_after,
                    "lesion_f1_before": f1_before,
                    "lesion_f1_after": f1_after,
                    "true_positive_regions_removed": outcome.lesion_counts_before[0]
                    - outcome.lesion_counts_after[0],
                    "regions_removed": outcome.regions_removed,
                }
            )

    if not rows:
        raise RuntimeError("No configuration produced a comparison row.")
    for column, target_column in (
        ("dice_p_value", "dice_p_value_fdr_bh"),
        ("dice_p_value_lesion_bearing", "dice_p_value_lesion_bearing_fdr_bh"),
    ):
        present = [row for row in rows if row[column] is not None]
        adjusted = benjamini_hochberg(np.asarray([row[column] for row in present], dtype=np.float64))
        for row in rows:
            row[target_column] = None
        for row, q_value in zip(present, adjusted, strict=True):
            row[target_column] = float(q_value)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "method_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_ROOT / "skipped.json").write_text(
        json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        "# UQ method comparison on the held-out test split",
        "",
        "Every method uses the same protocol: its own validation true-positive P95 as the",
        "normalizer, a frozen threshold of 1.0, and 8-connected predicted regions.",
        "",
        "Dice change is split because the overall figure mixes two effects. On lesion-free",
        "case-units Dice is 1.0 when the prediction is also empty, so clearing the last",
        "predicted region moves that case from 0.0 to 1.0. That is a false-positive",
        "clearance event, not a change in segmentation quality on a lesion.",
        "",
        "## Region-level separation of true from false positives",
        "",
        "| Model | View | Target | Method | AUC | FPR95 | TP regions | FP regions |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["region_auc"] is None:
            continue
        lines.append(
            f"| {row['model_label']} | {row['view']} | {row['lesion_target']} | {row['method_label']} | "
            f"{row['region_auc']:.4f} | {row['region_fpr95']:.4f} | "
            f"{row['test_true_positive_regions']} | {row['test_false_positive_regions']} |"
        )
    lines.extend(
        (
            "",
            "## Dice change, split by whether the case contains a lesion",
            "",
            "| Model | View | Target | Method | Overall | Lesion-bearing | 95% CI | FDR q | Lesion-free cleared |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for row in rows:
        cleared = f"{row['lesion_free_cleared_before']} -> {row['lesion_free_cleared_after']} / {row['lesion_free_cases']}"
        if row["dice_change_lesion_bearing"] is None:
            lines.append(
                f"| {row['model_label']} | {row['view']} | {row['lesion_target']} | {row['method_label']} | "
                f"{row['dice_change']:+.5f} | n/a | n/a | n/a | {cleared} |"
            )
            continue
        lines.append(
            f"| {row['model_label']} | {row['view']} | {row['lesion_target']} | {row['method_label']} | "
            f"{row['dice_change']:+.5f} | {row['dice_change_lesion_bearing']:+.5f} | "
            f"[{row['dice_ci_low_lesion_bearing']:+.5f}, {row['dice_ci_high_lesion_bearing']:+.5f}] | "
            f"{row['dice_p_value_lesion_bearing_fdr_bh']:.4f} | {cleared} |"
        )
    lines.extend(
        (
            "",
            "## Lesion-level detection",
            "",
            "| Model | View | Target | Method | Precision | Recall | F1 | TP regions removed | Regions removed |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for row in rows:
        lines.append(
            f"| {row['model_label']} | {row['view']} | {row['lesion_target']} | {row['method_label']} | "
            f"{row['lesion_precision_before']:.4f} -> {row['lesion_precision_after']:.4f} | "
            f"{row['lesion_recall_before']:.4f} -> {row['lesion_recall_after']:.4f} | "
            f"{row['lesion_f1_before']:.4f} -> {row['lesion_f1_after']:.4f} | "
            f"{row['true_positive_regions_removed']} | {row['regions_removed']} |"
        )
    if skipped:
        lines.extend(("", "## Skipped", ""))
        for entry in skipped:
            method = f" / {entry['method']}" if "method" in entry else ""
            lines.append(
                f"- {entry['model']} / {entry['view']} / {entry['lesion_target']}{method}: {entry['reason']}"
            )
    (OUTPUT_ROOT / "method_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
