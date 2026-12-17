"""Run paired case-level LGUQ significance tests on frozen evaluation records.

Generalizes the original A2-only script to all six registered WBBS models.
Skips a (view, lesion_target) configuration when its `filtered_records.jsonl`
is missing (e.g. a3_dual_decoder_cbam anterior/malignant, blocked by a
validation calibration failure) instead of failing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np


from wbbs_lguq.evaluation.significance import (  # noqa: E402
    benjamini_hochberg,
    paired_mean_inference,
)
from wbbs_lguq.paths import WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


WBBS_FILTERING_ROOT = WBBS_FILTERING
MODEL_NAMES = (
    "nnunet_single",
    "nnunetcbam_single",
    "nnunet_multihead",
    "nnunetcbam_multihead",
    "nnunet_multidecoder",
    "a3_dual_decoder_cbam",
)
CONFIGURATIONS = tuple(
    (view, target)
    for view in ("anterior", "posterior")
    for target in ("any", "benign", "malignant")
)
METRICS = ("dice", "sensitivity", "specificity", "false_positive_regions")


def _case_metrics(record: dict[str, object], *, filtered: bool) -> dict[str, float]:
    regions = record["regions"]
    included = [region for region in regions if not filtered or bool(region["kept"])]
    predicted_pixels = sum(int(region["area"]) for region in included)
    intersection_pixels = sum(int(region["ground_truth_overlap_pixels"]) for region in included)
    ground_truth_pixels = int(record["ground_truth_pixels"])
    total_pixels = int(record["height"]) * int(record["width"])
    denominator = predicted_pixels + ground_truth_pixels
    negatives = total_pixels - ground_truth_pixels
    false_positive_pixels = predicted_pixels - intersection_pixels
    return {
        "dice": 1.0 if denominator == 0 else (2.0 * intersection_pixels) / denominator,
        "sensitivity": 1.0 if ground_truth_pixels == 0 else intersection_pixels / ground_truth_pixels,
        "specificity": 1.0 if negatives == 0 else (negatives - false_positive_pixels) / negatives,
        "false_positive_regions": float(
            sum(int(region["ground_truth_overlap_pixels"]) == 0 for region in included)
        ),
    }


def _load_records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _format_p_value(value: float) -> str:
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def _run_model(model: str, split: str, permutations: int, bootstrap_resamples: int) -> None:
    lguq_root = WBBS_FILTERING_ROOT / model / "lguq"
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []

    for configuration_index, (view, target) in enumerate(CONFIGURATIONS):
        configuration_dir = lguq_root / split / view / target
        records_path = configuration_dir / "filtered_records.jsonl"
        if not records_path.is_file():
            failure_path = configuration_dir / "blocked_by_calibration_failure.json"
            reason = (
                json.loads(failure_path.read_text(encoding="utf-8"))["reason"]
                if failure_path.is_file()
                else "filtered_records.jsonl is missing, reason not recorded."
            )
            skipped.append({"view": view, "lesion_target": target, "reason": reason})
            log.info(f"{model}: skipping {view}/{target}: {reason}")
            continue

        records = _load_records(records_path)
        before = {metric: [] for metric in METRICS}
        after = {metric: [] for metric in METRICS}
        for record in records:
            baseline_metrics = _case_metrics(record, filtered=False)
            filtered_metrics = _case_metrics(record, filtered=True)
            for metric in METRICS:
                before[metric].append(baseline_metrics[metric])
                after[metric].append(filtered_metrics[metric])
        for metric_index, metric in enumerate(METRICS):
            result = paired_mean_inference(
                np.asarray(before[metric]),
                np.asarray(after[metric]),
                permutations=permutations,
                bootstrap_resamples=bootstrap_resamples,
                seed=10_000 * configuration_index + metric_index,
            )
            rows.append(
                {
                    "view": view,
                    "lesion_target": target,
                    "metric": metric,
                    **asdict(result),
                }
            )

    adjusted = benjamini_hochberg(
        np.asarray([row["permutation_p_value_two_sided"] for row in rows], dtype=np.float64)
    )
    for row, adjusted_p_value in zip(rows, adjusted, strict=True):
        row["permutation_p_value_fdr_bh"] = float(adjusted_p_value)

    output_directory = lguq_root / split / "significance"
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "paired_case_inference.json").write_text(
        json.dumps(
            {
                "model": model,
                "method": "paired_case_sign_flip_permutation",
                "alternative": "two-sided",
                "permutations": permutations,
                "bootstrap_resamples": bootstrap_resamples,
                "multiple_testing": f"Benjamini-Hochberg FDR across {len(rows)} tests",
                "skipped_configurations": skipped,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    lines = [
        f"# {model} LGUQ paired held-out-test inference",
        "",
        "Case-level two-sided sign-flip permutation tests; 95% paired bootstrap CIs.",
        f"FDR-adjusted p-values cover all {len(rows)} reported tests.",
        "",
        "| View / target | Metric | Change | 95% CI | Raw p | FDR p |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['view']} / {row['lesion_target']} | {row['metric']} | "
            f"{row['mean_change']:+.6f} | "
            f"[{row['bootstrap_ci_low']:+.6f}, {row['bootstrap_ci_high']:+.6f}] | "
            f"{_format_p_value(float(row['permutation_p_value_two_sided']))} | "
            f"{_format_p_value(float(row['permutation_p_value_fdr_bh']))} |"
        )
    if skipped:
        lines.append("")
        lines.append("Skipped (missing filtered_records.jsonl):")
        for entry in skipped:
            lines.append(f"- {entry['view']} / {entry['lesion_target']}: {entry['reason']}")
    (output_directory / "paired_case_inference.md").write_text("\n".join(lines), encoding="utf-8")
    log.info(output_directory)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test",), default="test")
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--model", choices=MODEL_NAMES, default=None, help="Run one model only.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)
    if args.permutations <= 0 or args.bootstrap_resamples <= 0:
        raise ValueError("permutations and bootstrap-resamples must be positive.")

    models = (args.model,) if args.model else MODEL_NAMES
    for model in models:
        _run_model(model, args.split, args.permutations, args.bootstrap_resamples)


if __name__ == "__main__":
    main()
