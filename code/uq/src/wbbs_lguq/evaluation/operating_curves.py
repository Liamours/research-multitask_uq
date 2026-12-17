"""Threshold-swept operating curves, the metric families this genre expects.

Three curves, all computed from stored region scores with no inference:

1. **DSC_AUC with FTP and FTN** (Mehta et al., MIDL 2020; QU-BraTS, MELBA
   1:2022:026). Dice on surviving regions as the uncertainty threshold sweeps,
   penalized for discarding correct positives and negatives. This is the only
   challenge-sanctioned filtering protocol among the three, and its penalty
   terms exist to defeat the degenerate solution of marking everything
   uncertain, which a single frozen threshold cannot detect.
2. **Error-retention curve area**. Lesion-level F1 as the most uncertain
   fraction of regions is progressively deferred. Lower area above the curve is
   better; the convention differs between papers, so the direction is stated in
   the output rather than assumed.
3. **Sensitivity against false positives per case**. The detection-community
   register. The existing records hold one point of this curve, at the frozen
   P95 threshold; this sweeps the whole thing and marks that point.

Run as a module:

    python -m wbbs_lguq.evaluation.operating_curves
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from tqdm import tqdm

# numpy renamed trapz to trapezoid in 2.0; the two virtual environments are on
# different major versions, so bind whichever exists.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

from wbbs_lguq.evaluation.comparison import validation_reference_quantile
from wbbs_lguq.evaluation.nine_model_comparison import (
    ALL_METHODS,
    METHOD_LABELS,
    MODEL_ORDER,
    OUTPUT_ROOT,
    TARGETS,
    VIEWS,
    build_cases,
    fit_and_score,
    fit_mahalanobis_across_targets,
    load_method_records,
    load_pguq_scores,
)


def sweep_thresholds(scores: np.ndarray, steps: int = 101) -> np.ndarray:
    """Quantiles of the observed scores, so every threshold retains something new."""
    if scores.size == 0:
        return np.asarray([])
    return np.unique(np.quantile(scores, np.linspace(0.0, 1.0, steps)))


def dsc_auc_with_penalties(
    scores: np.ndarray,
    is_true_positive: np.ndarray,
    areas: np.ndarray,
    overlaps: np.ndarray,
    ground_truth_pixels: int,
) -> dict[str, float]:
    """Dice across the retention sweep, plus filtered true-positive and true-negative fractions.

    A region is retained when its score is at or below the threshold. FTP is the
    fraction of true-positive regions discarded, FTN the fraction of
    false-positive regions retained that a perfect filter would have removed.
    """
    thresholds = sweep_thresholds(scores)
    if thresholds.size == 0:
        return {"dsc_auc": float("nan"), "ftp": float("nan"), "ftn": float("nan"), "score": float("nan")}
    dice_values, retained_tp, retained_fp = [], [], []
    total_true_positive = max(int(is_true_positive.sum()), 1)
    total_false_positive = max(int((~is_true_positive).sum()), 1)
    for threshold in thresholds:
        keep = scores <= threshold
        predicted = float(areas[keep].sum())
        intersection = float(overlaps[keep].sum())
        denominator = predicted + ground_truth_pixels
        dice_values.append(1.0 if denominator == 0 else 2.0 * intersection / denominator)
        retained_tp.append(float((keep & is_true_positive).sum()) / total_true_positive)
        retained_fp.append(float((keep & ~is_true_positive).sum()) / total_false_positive)
    coverage = np.linspace(0.0, 1.0, len(dice_values))
    dsc_auc = float(_trapezoid(dice_values, coverage)) if len(dice_values) > 1 else float(dice_values[0])
    ftp = float(_trapezoid([1.0 - v for v in retained_tp], coverage)) if len(retained_tp) > 1 else 0.0
    ftn = float(_trapezoid(retained_fp, coverage)) if len(retained_fp) > 1 else 0.0
    return {
        "dsc_auc": dsc_auc,
        "ftp": ftp,
        "ftn": ftn,
        "score": (dsc_auc + (1.0 - ftp) + (1.0 - ftn)) / 3.0,
    }


def retention_curve_area(scores: np.ndarray, is_true_positive: np.ndarray) -> float:
    """Area under lesion-level precision as the most uncertain regions are deferred.

    Higher is better: a good score defers false positives first, so precision on
    what remains rises quickly.
    """
    if scores.size == 0:
        return float("nan")
    order = np.argsort(scores)
    ordered = is_true_positive[order]
    kept_fractions = np.linspace(0.1, 1.0, 10)
    precisions = []
    for fraction in kept_fractions:
        count = max(int(round(fraction * ordered.size)), 1)
        window = ordered[:count]
        precisions.append(float(window.sum()) / float(window.size))
    return float(_trapezoid(precisions, kept_fractions) / (kept_fractions[-1] - kept_fractions[0]))


def sensitivity_versus_false_positives(
    scores: np.ndarray,
    is_true_positive: np.ndarray,
    case_count: int,
    frozen_threshold: float | None,
) -> dict[str, object]:
    """Lesion sensitivity against false positives per case across the sweep."""
    thresholds = sweep_thresholds(scores)
    total_true_positive = max(int(is_true_positive.sum()), 1)
    points = []
    for threshold in thresholds:
        keep = scores <= threshold
        points.append(
            {
                "threshold": float(threshold),
                "sensitivity": float((keep & is_true_positive).sum()) / total_true_positive,
                "false_positives_per_case": float((keep & ~is_true_positive).sum()) / case_count,
            }
        )
    frozen = None
    if frozen_threshold is not None:
        keep = scores <= frozen_threshold
        frozen = {
            "threshold": float(frozen_threshold),
            "sensitivity": float((keep & is_true_positive).sum()) / total_true_positive,
            "false_positives_per_case": float((keep & ~is_true_positive).sum()) / case_count,
        }
    return {"points": points, "frozen_operating_point": frozen}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[entry[1] for entry in MODEL_ORDER])
    args = parser.parse_args(argv)

    rows: list[dict[str, object]] = []
    curves: dict[str, object] = {}
    for backend, model, label in tqdm(
        [entry for entry in MODEL_ORDER if entry[1] in args.models], desc="models", unit="model"
    ):
        for view in VIEWS:
            joint = {
                target: records
                for target in TARGETS
                if (records := load_method_records(model, "val", view, target)) is not None
            }
            mahalanobis_model = fit_mahalanobis_across_targets(joint)
            for target in TARGETS:
                validation = load_method_records(model, "val", view, target)
                test = load_method_records(model, "test", view, target)
                if validation is None or test is None or not any(r["regions"] for r in test):
                    continue
                fitted_validation, fitted_test, _ = fit_and_score(
                    validation, test, mahalanobis_model
                )
                for split_scores, records in ((fitted_validation, validation), (fitted_test, test)):
                    pguq = load_pguq_scores(
                        model, "val" if records is validation else "test", view, target, records
                    )
                    if pguq:
                        split_scores.update(pguq)
                available = [
                    method
                    for method in ALL_METHODS
                    if method in fitted_test
                    or any(method in r for rec in test for r in rec["regions"])
                ]
                validation_cases = build_cases(validation, fitted_validation, available)
                test_cases = build_cases(test, fitted_test, available)
                areas = np.asarray([a for case in test_cases for a in case.areas], dtype=np.float64)
                overlaps = np.asarray(
                    [o for case in test_cases for o in case.overlap_totals], dtype=np.float64
                )
                is_true_positive = overlaps > 0
                ground_truth_pixels = sum(case.ground_truth_pixels for case in test_cases)
                if is_true_positive.all() or not is_true_positive.any():
                    continue
                for method in available:
                    scores = np.asarray(
                        [v for case in test_cases for v in case.scores.get(method, [])]
                    )
                    if scores.size != is_true_positive.size:
                        continue
                    frozen = validation_reference_quantile(validation_cases, method)
                    penalties = dsc_auc_with_penalties(
                        scores, is_true_positive, areas, overlaps, ground_truth_pixels
                    )
                    curve = sensitivity_versus_false_positives(
                        scores, is_true_positive, len(test_cases), frozen
                    )
                    rows.append(
                        {
                            "backend": backend,
                            "model": model,
                            "model_label": label,
                            "view": view,
                            "lesion_target": target,
                            "method": method,
                            "method_label": METHOD_LABELS[method],
                            "regions": int(scores.size),
                            **penalties,
                            "retention_precision_area": retention_curve_area(
                                scores, is_true_positive
                            ),
                            "frozen_sensitivity": None
                            if curve["frozen_operating_point"] is None
                            else curve["frozen_operating_point"]["sensitivity"],
                            "frozen_false_positives_per_case": None
                            if curve["frozen_operating_point"] is None
                            else curve["frozen_operating_point"]["false_positives_per_case"],
                        }
                    )
                    curves[f"{model}|{view}|{target}|{method}"] = curve

    if not rows:
        raise RuntimeError("No configuration produced an operating curve.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "operating_curves.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_ROOT / "operating_curves_points.json").write_text(
        json.dumps(curves, indent=2, sort_keys=True), encoding="utf-8"
    )

    by_method: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), []).append(row)
    lines = [
        "# Operating curves across the uncertainty threshold sweep",
        "",
        "Computed from stored region scores; no inference. Held-out test split.",
        "",
        "`DSC_AUC` is Dice on retained regions across the retention sweep, `FTP` the filtered",
        "true-positive fraction and `FTN` the retained false-positive fraction, following the",
        "QU-BraTS combined score `[DSC_AUC + (1-FTP) + (1-FTN)] / 3`. The penalty terms are the",
        "point: a single frozen threshold cannot detect a score that simply flags everything.",
        "",
        "`Retention precision area` is lesion precision as the most uncertain regions are",
        "deferred, higher being better. `Frozen` columns are the operating point the frozen",
        "validation P95 threshold actually lands on, so the curve and the reported point agree.",
        "",
        "| Method | Configurations | DSC_AUC | FTP | FTN | Combined | Retention precision | Frozen sensitivity | Frozen FP/case |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, entries in sorted(
        by_method.items(), key=lambda item: -float(np.mean([float(e["score"]) for e in item[1]]))
    ):
        def mean(key: str) -> float:
            values = [float(e[key]) for e in entries if e[key] is not None and np.isfinite(float(e[key]))]
            return float(np.mean(values)) if values else float("nan")

        lines.append(
            f"| {METHOD_LABELS[method]} | {len(entries)} | {mean('dsc_auc'):.4f} | "
            f"{mean('ftp'):.4f} | {mean('ftn'):.4f} | {mean('score'):.4f} | "
            f"{mean('retention_precision_area'):.4f} | {mean('frozen_sensitivity'):.4f} | "
            f"{mean('frozen_false_positives_per_case'):.4f} |"
        )
    (OUTPUT_ROOT / "operating_curves.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
