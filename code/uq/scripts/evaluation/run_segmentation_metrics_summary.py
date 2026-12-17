"""Aggregate the per-case segmentation metrics into manuscript tables, with confidence intervals
and a nine-model rank test.

Reads whatever ``run_segmentation_metrics_matrix.py`` wrote (one CSV per backend, since no single
virtual environment can load both), concatenates them, and reports three things:

1. A per-configuration table of every metric, macro-averaged over cases.
2. The same table restricted to lesion-present cases. This split is not cosmetic. Dice and IoU are
   defined as 1.0 when prediction and ground truth are both empty, and roughly a third of case-units
   per configuration contain no lesion of the selected class, so an all-cases mean is dominated by
   free perfect scores and mostly measures how often the class is absent. The lesion-present table is
   the one that describes segmentation quality; the all-cases table is kept because the existing
   filtering results in ``context/uq/baseline-comparison-results.md`` use that convention.
3. A Friedman omnibus test with the Nemenyi critical difference across all nine models, per view and
   lesion class, on the cases every model shares.

Boundary metrics are ``nan`` whenever either mask is empty, so they are averaged nan-aware and
reported with the count of cases where they were actually defined.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np


from wbbs_lguq.evaluation.significance import bootstrap_ci, friedman_nemenyi
from wbbs_lguq.paths import EVALUATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "segmentation_metrics_matrix"

PROSE_NAMES = {
    ("nnunet", "nnunet_single"): "nnU-Net, single-task",
    ("nnunet", "nnunetcbam_single"): "nnU-Net + CBAM, single-task",
    ("nnunet", "nnunet_multihead"): "nnU-Net, multi-task-head",
    ("nnunet", "nnunetcbam_multihead"): "nnU-Net + CBAM, multi-task-head",
    ("nnunet", "nnunet_multidecoder"): "nnU-Net, multi-task-decoder",
    ("nnunet", "a3_dual_decoder_cbam"): "nnU-Net + CBAM, multi-task-decoder",
    ("segformer", "segformer_single"): "SegFormer, single-task",
    ("segformer", "segformer_multihead"): "SegFormer, multi-task-head",
    ("segformer", "segformer_multidecoder"): "SegFormer, multi-task-decoder",
}
MODEL_ORDER = list(PROSE_NAMES)

OVERLAP_METRICS = ("dice", "iou", "sensitivity", "specificity", "precision", "balanced_accuracy")
BOUNDARY_METRICS = ("hausdorff_95", "assd", "nsd")
DETECTION_METRICS = ("detection_precision", "detection_recall", "detection_f1")
RANKED_METRICS = ("dice", "iou", "detection_f1")


def load_rows(split: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(OUTPUT_ROOT.glob(f"per_case_{split}*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise FileNotFoundError(f"No per_case_{split}*.csv under {OUTPUT_ROOT}. Run the matrix script first.")
    return rows


def format_mean_ci(values: np.ndarray, resamples: int) -> str:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "n/a"
    mean = float(finite.mean())
    if finite.size < 2:
        return f"{mean:.4f}"
    low, high = bootstrap_ci(finite, np.mean, resamples=resamples, seed=0)
    return f"{mean:.4f} [{low:.4f}, {high:.4f}]"


def configuration_table(rows: list[dict], lesion_present_only: bool, resamples: int) -> list[str]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if lesion_present_only and int(row["target_pixels"]) == 0:
            continue
        grouped[(row["backend"], row["model"], row["view"], row["lesion_class"])].append(row)

    metrics = OVERLAP_METRICS + DETECTION_METRICS + BOUNDARY_METRICS
    header = "| Model | View | Class | n | " + " | ".join(metrics) + " |"
    separator = "| --- | --- | --- | ---: | " + " | ".join(["---:"] * len(metrics)) + " |"
    lines = [header, separator]

    for key in sorted(grouped, key=lambda k: (MODEL_ORDER.index((k[0], k[1])), k[2], k[3])):
        backend, model, view, lesion_class = key
        group = grouped[key]
        cells = []
        for metric in metrics:
            values = np.array([float(r[metric]) for r in group], dtype=np.float64)
            if metric in BOUNDARY_METRICS:
                defined = int(np.isfinite(values).sum())
                cells.append(f"{format_mean_ci(values, resamples)} (n={defined})")
            else:
                cells.append(format_mean_ci(values, resamples))
        lines.append(
            f"| {PROSE_NAMES[(backend, model)]} | {view} | {lesion_class} | {len(group)} | "
            + " | ".join(cells) + " |"
        )
    return lines


def rank_tests(rows: list[dict], lesion_present_only: bool) -> list[str]:
    lines: list[str] = []
    by_key: dict[tuple, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if lesion_present_only and int(row["target_pixels"]) == 0:
            continue
        key = (row["view"], row["lesion_class"])
        model_key = f"{row['backend']}/{row['model']}"
        by_key[key][row["case_id"]][model_key] = row

    for metric in RANKED_METRICS:
        lines.append("")
        lines.append(f"### {metric}")
        lines.append("")
        for (view, lesion_class), cases in sorted(by_key.items()):
            complete = [
                case for case, per_model in cases.items()
                if len(per_model) == len(MODEL_ORDER)
                and all(np.isfinite(float(per_model[f"{b}/{m}"][metric])) for b, m in MODEL_ORDER)
            ]
            if len(complete) < 2:
                lines.append(f"- {view}/{lesion_class}: only {len(complete)} shared cases, skipped.")
                continue
            scores = np.array([
                [float(cases[case][f"{b}/{m}"][metric]) for b, m in MODEL_ORDER]
                for case in sorted(complete)
            ])
            result = friedman_nemenyi(scores)
            ranking = sorted(
                zip(MODEL_ORDER, result.average_ranks), key=lambda pair: pair[1]
            )
            lines.append(
                f"- **{view}/{lesion_class}** (n={result.case_count} shared cases): Friedman "
                f"chi2={result.statistic:.2f}, p={result.p_value:.3g}, Nemenyi critical difference="
                f"{result.critical_difference:.3f}"
            )
            best_name, best_rank = ranking[0]
            for (backend, model), rank in ranking:
                gap = rank - best_rank
                marker = "" if gap <= result.critical_difference else "  (separated from best)"
                lines.append(f"    - {rank:.2f}  {PROSE_NAMES[(backend, model)]}{marker}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--resamples", type=int, default=2000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    rows = load_rows(args.split)
    models_present = {(r["backend"], r["model"]) for r in rows}
    missing = [m for m in MODEL_ORDER if m not in models_present]

    lines = [
        f"# Segmentation metrics across all nine models ({args.split} split)",
        "",
        f"{len(models_present)} of {len(MODEL_ORDER)} registered models present, "
        f"{len(rows)} per-case rows. Means carry a 95% percentile bootstrap CI over cases "
        f"({args.resamples} resamples). Boundary metrics are nan when either mask is empty and are "
        "averaged nan-aware, with the count of cases where they were defined shown as n=.",
        "",
        "Normalized surface Dice uses a 2.0 px tolerance, a stated reporting choice rather than a "
        "derived constant; see `metrics/boundary.py`. Distances are in pixels, not millimetres, "
        "because the source PNGs carry no spacing metadata.",
        "",
    ]
    if missing:
        lines.append(
            "Missing models, run the matrix script for their backend: "
            + ", ".join(f"{b}/{m}" for b, m in missing)
        )
        lines.append("")

    lines.append("## Lesion-present cases only")
    lines.append("")
    lines.append(
        "The table that describes segmentation quality. Cases where the selected class is absent "
        "from the ground truth are excluded, because Dice and IoU award 1.0 for correctly predicting "
        "nothing and those free perfect scores otherwise dominate the mean."
    )
    lines.append("")
    lines.extend(configuration_table(rows, lesion_present_only=True, resamples=args.resamples))

    lines.append("")
    lines.append("## All cases")
    lines.append("")
    lines.append(
        "Kept for continuity with the filtering results in "
        "`context/uq/baseline-comparison-results.md`, which use this convention. Read the "
        "lesion-present table above for segmentation quality."
    )
    lines.append("")
    lines.extend(configuration_table(rows, lesion_present_only=False, resamples=args.resamples))

    lines.append("")
    lines.append("## Nine-model rank tests (lesion-present cases)")
    lines.append("")
    lines.append(
        "Friedman omnibus with the Nemenyi post-hoc critical difference, per view and lesion class, "
        "over cases where every model has a finite score. Average rank 1 is best. A rank test "
        "measures how consistently one model beats another and not by how much, so read it next to "
        "the effect sizes in the tables above rather than on its own."
    )
    lines.extend(rank_tests(rows, lesion_present_only=True))

    report = "\n".join(lines)
    output_path = OUTPUT_ROOT / f"summary_{args.split}.md"
    output_path.write_text(report, encoding="utf-8")
    log.info(report)
    log.info(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
