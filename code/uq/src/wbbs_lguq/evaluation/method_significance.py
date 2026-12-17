"""DeLong tests between UQ methods, written as a reproducible artifact.

Every ranking claim in the comparison rests on differences between region AUCs
computed on the same predicted regions of the same cases. Those AUCs are
correlated, and DeLong is the test for exactly that structure.

Two rules from the analyses lane, which owns `significance.py`, are followed here.

1. The test runs per configuration on its shared regions, and p-values are
   corrected across configurations with Benjamini-Hochberg. Pooling regions
   across configurations mixes different models' score scales. That is not a
   theoretical worry: pooled and per-configuration answers disagree in sign for
   the local gradient UQ-versus-area contrast once both backends are included.
2. `delong_roc_test` takes the class its scores are high for, which is the
   opposite of `region_roc_auc`'s argument name. Uncertainty scores are high for
   false positives, so the negated true-positive flag is passed.

Run as a module:

    python -m wbbs_lguq.evaluation.method_significance
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from tqdm import tqdm

from wbbs_lguq.evaluation.discrimination import region_roc_auc
from wbbs_lguq.evaluation.nine_model_comparison import (
    ALL_METHODS,
    METHOD_LABELS,
    MODEL_ORDER,
    OUTPUT_ROOT,
    SUPERVISED_METHODS,
    TARGETS,
    VIEWS,
    build_cases,
    fit_and_score,
    fit_mahalanobis_across_targets,
    load_method_records,
    load_pguq_scores,
)
from wbbs_lguq.evaluation.significance import benjamini_hochberg, delong_roc_test

REFERENCE = "lguq"


def collect(models: Sequence[str]) -> list[dict[str, object]]:
    """Per-configuration scores and labels for every method that has them."""
    collected: list[dict[str, object]] = []
    for backend, model, label in tqdm(
        [entry for entry in MODEL_ORDER if entry[1] in models], desc="models", unit="model"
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
                pguq_test = load_pguq_scores(model, "test", view, target, test)
                if pguq_test:
                    fitted_test.update(pguq_test)
                available = [
                    method
                    for method in ALL_METHODS
                    if method in fitted_test
                    or any(method in r for rec in test for r in rec["regions"])
                ]
                cases = build_cases(test, fitted_test, available)
                is_true_positive = np.asarray(
                    [value > 0 for case in cases for value in case.overlap_totals]
                )
                if is_true_positive.all() or not is_true_positive.any():
                    continue
                scores = {
                    method: np.asarray([v for case in cases for v in case.scores.get(method, [])])
                    for method in available
                }
                scores = {k: v for k, v in scores.items() if v.size == is_true_positive.size}
                collected.append(
                    {
                        "backend": backend,
                        "model": model,
                        "model_label": label,
                        "view": view,
                        "lesion_target": target,
                        "scores": scores,
                        "is_true_positive": is_true_positive,
                    }
                )
    return collected


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[entry[1] for entry in MODEL_ORDER])
    parser.add_argument("--reference", default=REFERENCE)
    args = parser.parse_args(argv)

    collected = collect(args.models)
    if not collected:
        raise RuntimeError("No configuration produced comparable scores.")

    rows: list[dict[str, object]] = []
    for entry in collected:
        scores = entry["scores"]  # type: ignore[assignment]
        labels = entry["is_true_positive"]  # type: ignore[assignment]
        if args.reference not in scores:
            continue
        for method, values in scores.items():
            if method == args.reference:
                continue
            result = delong_roc_test(scores[args.reference], values, ~labels)
            rows.append(
                {
                    "backend": entry["backend"],
                    "model": entry["model"],
                    "model_label": entry["model_label"],
                    "view": entry["view"],
                    "lesion_target": entry["lesion_target"],
                    "reference": args.reference,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "method_supervised": method in SUPERVISED_METHODS,
                    "regions": int(labels.size),
                    "auc_reference": region_roc_auc(scores[args.reference], labels),
                    "auc_method": region_roc_auc(values, labels),
                    "auc_difference": region_roc_auc(scores[args.reference], labels)
                    - region_roc_auc(values, labels),
                    "z_statistic": float(result.z_statistic),
                    "p_value": float(result.p_value),
                }
            )
    if not rows:
        raise RuntimeError("No contrast could be formed against the reference method.")

    # Correct across all contrasts reported here, which is the family a reader sees.
    adjusted = benjamini_hochberg(np.asarray([row["p_value"] for row in rows], dtype=np.float64))
    for row, q_value in zip(rows, adjusted, strict=True):
        row["p_value_fdr_bh"] = float(q_value)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "method_delong.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_method: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), []).append(row)

    lines = [
        f"# DeLong contrasts against {METHOD_LABELS[args.reference]}, held-out test split",
        "",
        "One test per configuration on its own shared regions, then Benjamini-Hochberg across",
        f"all {len(rows)} contrasts. Pooling regions across configurations is not done, because it",
        "mixes score scales between models; pooled and per-configuration answers disagree in sign",
        "for the area-control contrast once both backends are included.",
        "",
        "A positive difference favours the reference method.",
        "",
        "| Method | Supervised | Configurations | Mean AUC difference | Reference better | Method better | Not significant |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, entries in sorted(
        by_method.items(),
        key=lambda item: float(np.mean([float(e["auc_difference"]) for e in item[1]])),
    ):
        differences = [float(entry["auc_difference"]) for entry in entries]
        better = sum(
            1 for entry in entries
            if float(entry["p_value_fdr_bh"]) < 0.05 and float(entry["auc_difference"]) > 0
        )
        worse = sum(
            1 for entry in entries
            if float(entry["p_value_fdr_bh"]) < 0.05 and float(entry["auc_difference"]) < 0
        )
        lines.append(
            f"| {METHOD_LABELS[method]} | {'yes' if method in SUPERVISED_METHODS else 'no'} | "
            f"{len(entries)} | {np.mean(differences):+.4f} | {better} | {worse} | "
            f"{len(entries) - better - worse} |"
        )
    lines.extend(
        (
            "",
            "## Every contrast",
            "",
            "| Model | View | Target | Method | AUC ref | AUC method | Difference | FDR q |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        )
    )
    for row in rows:
        lines.append(
            f"| {row['model_label']} | {row['view']} | {row['lesion_target']} | "
            f"{row['method_label']} | {float(row['auc_reference']):.4f} | "
            f"{float(row['auc_method']):.4f} | {float(row['auc_difference']):+.4f} | "
            f"{float(row['p_value_fdr_bh']):.4g} |"
        )
    (OUTPUT_ROOT / "method_delong.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUT_ROOT / "method_delong_meta.json").write_text(
        json.dumps(
            {
                "reference_method": args.reference,
                "test": "DeLong, two correlated ROC AUCs on the same regions",
                "unit": "one configuration (model x view x lesion class)",
                "configurations": len(collected),
                "contrasts": len(rows),
                "multiple_testing": f"Benjamini-Hochberg across {len(rows)} contrasts",
                "label_convention": (
                    "delong_roc_test receives the false-positive flag, because uncertainty "
                    "scores are high for false positives; region_roc_auc takes the "
                    "true-positive flag for the same quantity"
                ),
                "pooling": "not used; pooling mixes score scales across models",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(OUTPUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
