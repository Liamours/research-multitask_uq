"""Analyze only complete PGUQ held-out outputs with paired FDR inference."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


from wbbs_lguq.evaluation.significance import benjamini_hochberg, paired_mean_inference  # noqa: E402
from wbbs_lguq.paths import WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


METRICS = ("dice", "sensitivity", "specificity", "false_positive_regions")


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected an object: {path}")
    return value


def _complete_configuration(root: Path, view: str, target: str, expected_cases: int) -> tuple[list[dict[str, object]], dict[str, object]] | None:
    run = root / "test" / view / target
    paths = (run / "summary.json", run / "filtered_records.jsonl", root / "val" / view / target / "calibration.json")
    if not all(path.is_file() for path in paths):
        return None
    records = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines() if line.strip()]
    case_ids = [str(record.get("case_id", "")) for record in records]
    if len(records) != expected_cases or len(set(case_ids)) != expected_cases or not all(case_ids):
        return None
    for record in records:
        if not isinstance(record.get("before"), dict) or not isinstance(record.get("after"), dict):
            raise RuntimeError(f"Invalid PGUQ filtering record in {paths[1]}")
    return records, _load_json(paths[0])


def _format_p_value(value: float) -> str:
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="nnunet_single")
    parser.add_argument("--expected-test-cases", type=int, default=293)
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)
    if args.expected_test_cases <= 0 or args.permutations <= 0 or args.bootstrap_resamples <= 0:
        parser.error("case count, permutations, and bootstrap resamples must be positive.")

    root = WBBS_FILTERING / args.model / "pguq"
    completed: list[tuple[str, str, list[dict[str, object]], dict[str, object]]] = []
    incomplete: list[dict[str, object]] = []
    for view in ("anterior", "posterior"):
        for target in ("benign", "malignant"):
            result = _complete_configuration(root, view, target, args.expected_test_cases)
            if result is None:
                incomplete.append({"view": view, "lesion_target": target})
            else:
                records, summary = result
                completed.append((view, target, records, summary))
    if not completed:
        raise RuntimeError("No complete PGUQ held-out configurations are available for analysis.")

    rows: list[dict[str, object]] = []
    performance_rows: list[dict[str, object]] = []
    for configuration_index, (view, target, records, summary) in enumerate(completed):
        performance_rows.append(
            {
                "view": view,
                "lesion_target": target,
                "case_count": summary["case_count"],
                "dice_before": summary["before"]["dice"],
                "dice_after": summary["after"]["dice"],
                "sensitivity_before": summary["before"]["sensitivity"],
                "sensitivity_after": summary["after"]["sensitivity"],
                "specificity_before": summary["before"]["specificity"],
                "specificity_after": summary["after"]["specificity"],
                "false_positives_per_case_before": summary["false_positives_per_case_before"],
                "false_positives_per_case_after": summary["false_positives_per_case_after"],
                "candidate_pixels": summary["candidate_pixels"],
                "kept_pixels": summary["kept_pixels"],
                "removed_pixels": summary["removed_pixels"],
            }
        )
        for metric_index, metric in enumerate(METRICS):
            before = np.asarray([float(record["before"][metric]) for record in records])
            after = np.asarray([float(record["after"][metric]) for record in records])
            result = paired_mean_inference(
                before,
                after,
                permutations=args.permutations,
                bootstrap_resamples=args.bootstrap_resamples,
                seed=10_000 * configuration_index + metric_index,
            )
            rows.append({"view": view, "lesion_target": target, "metric": metric, **result.__dict__})
    adjusted = benjamini_hochberg(np.asarray([row["permutation_p_value_two_sided"] for row in rows], dtype=np.float64))
    for row, q_value in zip(rows, adjusted, strict=True):
        row["permutation_p_value_fdr_bh"] = float(q_value)

    output = root / "test" / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "split": "test",
        "expected_test_cases": args.expected_test_cases,
        "complete_configurations": [{"view": view, "lesion_target": target} for view, target, _, _ in completed],
        "incomplete_configurations_excluded": incomplete,
        "method": "paired_case_sign_flip_permutation",
        "permutations": args.permutations,
        "bootstrap_resamples": args.bootstrap_resamples,
        "multiple_testing": f"Benjamini-Hochberg FDR across {len(rows)} tests",
        "performance": performance_rows,
        "inference": rows,
    }
    (output / "analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output / "performance_before_after.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(performance_rows[0]))
        writer.writeheader()
        writer.writerows(performance_rows)
    lines = [
        f"# {args.model} PGUQ held-out analysis",
        "",
        "Complete test configurations only; incomplete outputs are excluded.",
        f"FDR-adjusted p-values cover {len(rows)} tests.",
        "",
        "| View / target | Metric | Change | 95% CI | Raw p | FDR q |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['view']} / {row['lesion_target']} | {row['metric']} | "
            f"{float(row['mean_change']):+.6f} | "
            f"[{float(row['bootstrap_ci_low']):+.6f}, {float(row['bootstrap_ci_high']):+.6f}] | "
            f"{_format_p_value(float(row['permutation_p_value_two_sided']))} | "
            f"{_format_p_value(float(row['permutation_p_value_fdr_bh']))} |"
        )
    if incomplete:
        lines.extend(("", "Excluded incomplete configurations:"))
        lines.extend(f"- {row['view']} / {row['lesion_target']}" for row in incomplete)
    (output / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    log.info(output)


if __name__ == "__main__":
    main()
