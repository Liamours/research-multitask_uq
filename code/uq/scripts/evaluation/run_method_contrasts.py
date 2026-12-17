"""Head-to-head contrasts between region-scoring methods.

The per-method table tests only whether each method changes its own baseline.
That cannot support a claim that one method beats another, which needs a paired
contrast on the same cases. This script supplies two of them:

1. Frozen-protocol contrast: each method calibrated at its own validation
   true-positive P95, threshold 1.0, then LGUQ compared against each baseline on
   identical cases.
2. Matched-budget contrast: every method removes exactly as many test regions as
   LGUQ does, which removes the confound that the P95 rule equalizes validation
   true-positive retention rather than the size of the intervention. Scores with
   heavy tie mass, notably reciprocal area, otherwise operate at a different
   budget.

Configurations share one patient cohort and overlap heavily across views and
lesion targets, so they are dependent replicates. Contrasts are aggregated at
configuration level and the per-case pooled test is reported alongside as a
secondary, anti-conservative figure.

Reads stored records only. No inference.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from tqdm import tqdm


from wbbs_lguq.evaluation.comparison import (  # noqa: E402
    BASELINE_SCORES,
    METHOD_LABELS,
    METHODS,
    MODEL_NAMES,
    count_boundary_ties,
    evaluate_keep,
    flatten_scores,
    iter_configurations,
    lesion_precision_recall_f1,
    load_configuration,
    matched_budget_keep,
    threshold_keep,
    validation_reference_p95,
)
from wbbs_lguq.evaluation.discrimination import region_roc_auc  # noqa: E402
from wbbs_lguq.evaluation.significance import (  # noqa: E402
    benjamini_hochberg,
    paired_bootstrap_mean_ci,
    paired_mean_inference,
    paired_sign_flip_p_value,
)
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "uq_method_comparison"
REFERENCE = "lguq"


def _contrast(
    label: str,
    baseline_values: np.ndarray,
    reference_values: np.ndarray,
    permutations: int,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    """Paired contrast of ``reference - baseline`` over configurations."""
    result = paired_mean_inference(
        baseline_values,
        reference_values,
        permutations=permutations,
        bootstrap_resamples=resamples,
        seed=seed,
    )
    return {
        "contrast": label,
        "unit_count": result.case_count,
        "mean_reference": result.mean_after,
        "mean_baseline": result.mean_before,
        "mean_difference": result.mean_change,
        "ci_low": result.bootstrap_ci_low,
        "ci_high": result.bootstrap_ci_high,
        "p_value": result.permutation_p_value_two_sided,
        "reference_better_in": int((reference_values > baseline_values).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument(
        "--tie-draws",
        type=int,
        default=20,
        help="Random tie-breaks averaged when matching the removal budget.",
    )
    parser.add_argument("--seed", type=int, default=42)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)
    if args.tie_draws <= 0:
        parser.error("--tie-draws must be positive.")

    per_configuration: list[dict[str, object]] = []
    pooled_cases: dict[tuple[str, str], list[np.ndarray]] = {}
    skipped: list[dict[str, str]] = []

    for model, view, target in tqdm(
        iter_configurations(args.models), desc="configurations", unit="cfg"
    ):
        validation = load_configuration(FILTERING_ROOT, model, "val", view, target)
        test = load_configuration(FILTERING_ROOT, model, "test", view, target)
        if validation is None or test is None:
            continue
        outcomes: dict[str, object] = {}
        matched: dict[str, object] = {}
        aucs: dict[str, float] = {}
        usable = True
        for method in METHODS:
            scores, labels = flatten_scores(test, method)
            reference_p95 = None if not scores else validation_reference_p95(validation, method)
            if not scores or reference_p95 is None:
                skipped.append(
                    {
                        "model": model,
                        "view": view,
                        "lesion_target": target,
                        "method": method,
                        "reason": "no scores or no validation true-positive pool",
                    }
                )
                usable = False
                break
            outcomes[method] = evaluate_keep(test, threshold_keep(test, method, reference_p95))
            if any(labels) and not all(labels):
                aucs[method] = region_roc_auc(scores, labels)
        if not usable:
            continue

        budget = outcomes[REFERENCE].regions_removed  # type: ignore[union-attr]
        tie_spread: dict[str, tuple[float, float, int]] = {}
        for method in METHODS:
            group, _ = count_boundary_ties(test, method, budget)
            draws = []
            for repeat in range(args.tie_draws):
                generator = np.random.default_rng(args.seed + repeat)
                draws.append(evaluate_keep(test, matched_budget_keep(test, method, budget, generator)))
            changes = [float((d.dice_after - d.dice_before).mean()) for d in draws]
            f1_values = [lesion_precision_recall_f1(d.lesion_counts_after)[2] for d in draws]
            matched[method] = draws[0]
            tie_spread[method] = (
                float(np.mean(changes)),
                float(np.max(changes) - np.min(changes)),
                group,
            )
            matched[f"{method}__f1"] = float(np.mean(f1_values))

        entry: dict[str, object] = {"model": model, "view": view, "lesion_target": target}
        for method in METHODS:
            outcome = outcomes[method]  # type: ignore[assignment]
            positive = outcome.lesion_bearing
            entry[f"{method}__dice_change"] = float(
                (outcome.dice_after - outcome.dice_before).mean()
            )
            entry[f"{method}__dice_change_lesion_bearing"] = (
                float((outcome.dice_after[positive] - outcome.dice_before[positive]).mean())
                if positive.any()
                else float("nan")
            )
            entry[f"{method}__lesion_f1_after"] = lesion_precision_recall_f1(
                outcome.lesion_counts_after
            )[2]
            entry[f"{method}__regions_removed"] = outcome.regions_removed
            entry[f"{method}__auc"] = aucs.get(method, float("nan"))
            mean_change, spread, group = tie_spread[method]
            entry[f"{method}__dice_change_matched"] = mean_change
            entry[f"{method}__matched_tie_spread"] = spread
            entry[f"{method}__matched_boundary_tie_group"] = group
            entry[f"{method}__lesion_f1_after_matched"] = matched[f"{method}__f1"]
        entry["matched_budget"] = budget
        per_configuration.append(entry)

        for baseline in BASELINE_SCORES:
            for metric, reference_array, baseline_array in (
                (
                    "dice_after",
                    outcomes[REFERENCE].dice_after,  # type: ignore[union-attr]
                    outcomes[baseline].dice_after,  # type: ignore[union-attr]
                ),
                (
                    "dice_after_lesion_bearing",
                    outcomes[REFERENCE].dice_after[outcomes[REFERENCE].lesion_bearing],  # type: ignore[union-attr]
                    outcomes[baseline].dice_after[outcomes[baseline].lesion_bearing],  # type: ignore[union-attr]
                ),
            ):
                if reference_array.size == 0:
                    continue
                pooled_cases.setdefault((baseline, metric), []).append(
                    reference_array - baseline_array
                )

    if not per_configuration:
        raise RuntimeError("No configuration produced a contrast.")
    table = {key: np.asarray([row[key] for row in per_configuration], dtype=np.float64)
             for key in per_configuration[0]
             if key not in {"model", "view", "lesion_target"}}
    configuration_count = len(per_configuration)

    contrasts: list[dict[str, object]] = []
    seed = 0
    for baseline in BASELINE_SCORES:
        for metric, suffix in (
            ("Dice change, overall", "__dice_change"),
            ("Dice change, lesion-bearing cases", "__dice_change_lesion_bearing"),
            ("Dice change, matched removal budget", "__dice_change_matched"),
            ("Lesion F1 after filtering", "__lesion_f1_after"),
            ("Lesion F1 after, matched budget", "__lesion_f1_after_matched"),
            ("Region AUC", "__auc"),
        ):
            reference_values = table[f"{REFERENCE}{suffix}"]
            baseline_values = table[f"{baseline}{suffix}"]
            finite = np.isfinite(reference_values) & np.isfinite(baseline_values)
            if not finite.any():
                continue
            seed += 1
            contrasts.append(
                {
                    "baseline": baseline,
                    "baseline_label": METHOD_LABELS[baseline],
                    "metric": metric,
                    **_contrast(
                        f"{METHOD_LABELS[REFERENCE]} - {METHOD_LABELS[baseline]}",
                        baseline_values[finite],
                        reference_values[finite],
                        args.permutations,
                        args.bootstrap_resamples,
                        seed,
                    ),
                }
            )
    adjusted = benjamini_hochberg(np.asarray([row["p_value"] for row in contrasts], dtype=np.float64))
    for row, q_value in zip(contrasts, adjusted, strict=True):
        row["p_value_fdr_bh"] = float(q_value)

    pooled: list[dict[str, object]] = []
    for (baseline, metric), chunks in pooled_cases.items():
        differences = np.concatenate(chunks)
        low, high = paired_bootstrap_mean_ci(
            np.zeros_like(differences), differences, resamples=args.bootstrap_resamples, seed=1
        )
        pooled.append(
            {
                "baseline": baseline,
                "metric": metric,
                "case_count": int(differences.size),
                "mean_difference": float(differences.mean()),
                "ci_low": low,
                "ci_high": high,
                "p_value": paired_sign_flip_p_value(
                    np.zeros_like(differences), differences, permutations=args.permutations, seed=1
                ),
            }
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "method_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    with (OUTPUT_ROOT / "per_configuration_methods.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_configuration[0]))
        writer.writeheader()
        writer.writerows(per_configuration)
    (OUTPUT_ROOT / "method_contrasts.json").write_text(
        json.dumps(
            {
                "reference_method": REFERENCE,
                "configuration_count": configuration_count,
                "unit_of_analysis": "one configuration (model x view x lesion target)",
                "dependence_note": (
                    "Configurations share one patient cohort and overlap across views and lesion "
                    "targets, so they are dependent replicates rather than independent samples."
                ),
                "test": "two-sided paired sign-flip permutation on configuration means",
                "permutations": args.permutations,
                "bootstrap_resamples": args.bootstrap_resamples,
                "multiple_testing": f"Benjamini-Hochberg across {len(contrasts)} contrasts",
                "contrasts": contrasts,
                "pooled_per_case_secondary": pooled,
                "skipped": skipped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Head-to-head method contrasts",
        "",
        f"Reference method: {METHOD_LABELS[REFERENCE]}. Positive means the reference is higher.",
        f"Unit of analysis: one configuration, {configuration_count} of them.",
        "",
        "Configurations share one patient cohort and overlap across views and lesion targets,",
        "so they are dependent replicates. Treat the counts as descriptive, not as a sample size.",
        "",
        "| Baseline | Metric | Difference | 95% CI | p | FDR q | Reference better in |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in contrasts:
        lines.append(
            f"| {row['baseline_label']} | {row['metric']} | {row['mean_difference']:+.5f} | "
            f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}] | {row['p_value']:.4f} | "
            f"{row['p_value_fdr_bh']:.4f} | {row['reference_better_in']}/{row['unit_count']} |"
        )
    lines.extend(
        (
            "",
            "## Removal budget by method",
            "",
            "The frozen P95 rule equalizes validation true-positive retention, not the number of",
            "regions removed. Totals over all configurations:",
            "",
            "| Method | Regions removed at frozen threshold | Mean boundary tie group at matched budget | Mean Dice spread across tie-breaks |",
            "| --- | ---: | ---: | ---: |",
        )
    )
    for method in METHODS:
        lines.append(
            f"| {METHOD_LABELS[method]} | {int(table[f'{method}__regions_removed'].sum())} | "
            f"{table[f'{method}__matched_boundary_tie_group'].mean():.1f} | "
            f"{table[f'{method}__matched_tie_spread'].mean():.5f} |"
        )
    lines.extend(
        (
            "",
            "## Secondary: per-case pooled contrasts",
            "",
            "Pooling every case across configurations ignores the nesting and is anti-conservative.",
            "Reported for completeness only.",
            "",
            "| Baseline | Metric | Cases | Difference | 95% CI | p |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        )
    )
    for row in pooled:
        lines.append(
            f"| {METHOD_LABELS[row['baseline']]} | {row['metric']} | {row['case_count']} | "
            f"{row['mean_difference']:+.5f} | [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}] | "
            f"{row['p_value']:.4f} |"
        )
    (OUTPUT_ROOT / "method_contrasts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
