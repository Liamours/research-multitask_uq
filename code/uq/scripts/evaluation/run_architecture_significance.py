"""Architecture-comparison significance testing: single-task vs multi-task-head vs
multi-task-decoder, both for plain nnU-Net (A1/A2/A3) and nnU-Net+CBAM
(A1cbam/A2cbam/A3cbam), malignant lesion target.

Distinct from `run_lguq_significance.py`, which tests whether LGUQ filtering changes
a given model's own metrics. This script compares the three architectures to each
other on identical test cases (all three datasets share split_seed42.csv), per the
open item in `context/nnunetv2/novelty-proof.md`: paired Wilcoxon on continuous
metrics, Cochran's Q on binary lesion-detection outcomes.

Per-case data source: the "before" (unfiltered baseline) region breakdown already
computed for each model's LGUQ evaluation
(`output/wbbs_filtering/<model>/lguq/test/<view>/malignant/records.jsonl`), which is
the same baseline Dice/sensitivity/specificity reported in the "before" columns of
`context/general/wbbs-experiment-reference.md` section 8.

The CBAM triplet is missing multi-task-decoder+CBAM's anterior/malignant records
entirely (blocked upstream by an LGUQ validation calibration failure, not something
this script can work around) — that view is skipped for the CBAM run, not imputed.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np


from wbbs_lguq.evaluation.significance import (  # noqa: E402
    benjamini_hochberg,
    cochrans_q_test,
    wilcoxon_signed_rank_p_value,
)
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


WBBS_FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "architecture_significance"
MODEL_SETS = {
    "plain": ("nnunet_single", "nnunet_multihead", "nnunet_multidecoder"),
    "cbam": ("nnunetcbam_single", "nnunetcbam_multihead", "a3_dual_decoder_cbam"),
}
ARCHITECTURE_LABELS = {
    "nnunet_single": "single-task",
    "nnunetcbam_single": "single-task+CBAM",
    "nnunet_multihead": "multi-task-head",
    "nnunetcbam_multihead": "multi-task-head+CBAM",
    "nnunet_multidecoder": "multi-task-decoder",
    "a3_dual_decoder_cbam": "multi-task-decoder+CBAM",
}
VIEWS = ("anterior", "posterior")
LESION_TARGET = "malignant"
CONTINUOUS_METRICS = ("dice", "sensitivity", "specificity")


def _case_metrics(record: dict[str, object]) -> dict[str, float]:
    """Baseline (unfiltered) per-case metrics, matching run_lguq_significance.py."""
    regions = record["regions"]
    predicted_pixels = sum(int(region["area"]) for region in regions)
    intersection_pixels = sum(int(region["ground_truth_overlap_pixels"]) for region in regions)
    ground_truth_pixels = int(record["ground_truth_pixels"])
    total_pixels = int(record["height"]) * int(record["width"])
    denominator = predicted_pixels + ground_truth_pixels
    negatives = total_pixels - ground_truth_pixels
    false_positive_pixels = predicted_pixels - intersection_pixels
    return {
        "dice": 1.0 if denominator == 0 else (2.0 * intersection_pixels) / denominator,
        "sensitivity": 1.0 if ground_truth_pixels == 0 else intersection_pixels / ground_truth_pixels,
        "specificity": 1.0 if negatives == 0 else (negatives - false_positive_pixels) / negatives,
        "ground_truth_pixels": ground_truth_pixels,
        "detected": intersection_pixels > 0,
    }


def _records_path(model: str, view: str) -> Path:
    return WBBS_FILTERING_ROOT / model / "lguq" / "test" / view / LESION_TARGET / "records.jsonl"


def _load_records_by_case(model: str, view: str) -> dict[str, dict[str, object]]:
    records = [json.loads(line) for line in _records_path(model, view).read_text(encoding="utf-8").splitlines()]
    return {record["case_id"]: record for record in records}


def _run_view(architectures: tuple[str, ...], view: str) -> dict[str, object]:
    missing = [model for model in architectures if not _records_path(model, view).is_file()]
    if missing:
        return {
            "view": view,
            "skipped": True,
            "reason": f"records.jsonl missing for: {', '.join(ARCHITECTURE_LABELS[m] for m in missing)}",
        }

    records_by_model = {model: _load_records_by_case(model, view) for model in architectures}
    case_ids = set(records_by_model[architectures[0]])
    for model in architectures[1:]:
        other_ids = set(records_by_model[model])
        if other_ids != case_ids:
            raise ValueError(f"{view}: case_id sets differ between {architectures[0]} and {model}.")
    case_ids = sorted(case_ids)

    metrics_by_model = {
        model: {case_id: _case_metrics(records_by_model[model][case_id]) for case_id in case_ids}
        for model in architectures
    }

    wilcoxon_rows: list[dict[str, object]] = []
    pairs = [
        (architectures[0], architectures[1]),
        (architectures[0], architectures[2]),
        (architectures[1], architectures[2]),
    ]
    for metric in CONTINUOUS_METRICS:
        for model_a, model_b in pairs:
            values_a = np.array([metrics_by_model[model_a][case_id][metric] for case_id in case_ids])
            values_b = np.array([metrics_by_model[model_b][case_id][metric] for case_id in case_ids])
            p_value = wilcoxon_signed_rank_p_value(values_a, values_b)
            wilcoxon_rows.append(
                {
                    "metric": metric,
                    "model_a": ARCHITECTURE_LABELS[model_a],
                    "model_b": ARCHITECTURE_LABELS[model_b],
                    "mean_a": float(values_a.mean()),
                    "mean_b": float(values_b.mean()),
                    "mean_difference_b_minus_a": float((values_b - values_a).mean()),
                    "wilcoxon_p_value": p_value,
                }
            )
    adjusted = benjamini_hochberg(
        np.asarray([row["wilcoxon_p_value"] for row in wilcoxon_rows], dtype=np.float64)
    )
    for row, adjusted_p_value in zip(wilcoxon_rows, adjusted, strict=True):
        row["wilcoxon_p_value_fdr_bh"] = float(adjusted_p_value)

    # Cochran's Q on binary lesion detection, restricted to cases with a real
    # malignant lesion in ground truth (detection is undefined otherwise).
    detectable_case_ids = [
        case_id for case_id in case_ids if metrics_by_model[architectures[0]][case_id]["ground_truth_pixels"] > 0
    ]
    outcomes = np.array(
        [[int(metrics_by_model[model][case_id]["detected"]) for model in architectures] for case_id in detectable_case_ids]
    )
    q_statistic, q_p_value, q_df = cochrans_q_test(outcomes)
    detection_rates = {
        ARCHITECTURE_LABELS[model]: float(outcomes[:, index].mean())
        for index, model in enumerate(architectures)
    }

    return {
        "view": view,
        "skipped": False,
        "case_count": len(case_ids),
        "wilcoxon": wilcoxon_rows,
        "cochrans_q": {
            "cases_with_malignant_ground_truth": len(detectable_case_ids),
            "detection_rate": detection_rates,
            "statistic": q_statistic,
            "p_value": q_p_value,
            "degrees_of_freedom": q_df,
        },
    }


def _run_variant(variant: str) -> dict[str, object]:
    architectures = MODEL_SETS[variant]
    results = [_run_view(architectures, view) for view in VIEWS]
    return {
        "variant": variant,
        "architectures": [ARCHITECTURE_LABELS[model] for model in architectures],
        "results": results,
    }


def _write_variant_markdown(lines: list[str], variant_result: dict[str, object]) -> None:
    architectures_label = " vs ".join(variant_result["architectures"])
    lines.append(f"## {variant_result['variant']}: {architectures_label}")
    lines.append("")
    for result in variant_result["results"]:
        if result["skipped"]:
            lines.append(f"### {result['view']}: skipped")
            lines.append("")
            lines.append(result["reason"])
            lines.append("")
            continue
        lines.append(f"### {result['view']} ({result['case_count']} cases)")
        lines.append("")
        lines.append("#### Wilcoxon signed-rank (paired, per case)")
        lines.append("")
        lines.append("| Metric | A | B | Mean A | Mean B | Mean B-A | Raw p | FDR p |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for row in result["wilcoxon"]:
            lines.append(
                f"| {row['metric']} | {row['model_a']} | {row['model_b']} | "
                f"{row['mean_a']:.4f} | {row['mean_b']:.4f} | {row['mean_difference_b_minus_a']:+.4f} | "
                f"{row['wilcoxon_p_value']:.4f} | {row['wilcoxon_p_value_fdr_bh']:.4f} |"
            )
        lines.append("")
        q = result["cochrans_q"]
        lines.append(
            f"#### Cochran's Q: lesion detection across all three architectures "
            f"({q['cases_with_malignant_ground_truth']} cases with a malignant lesion in ground truth)"
        )
        lines.append("")
        rates = ", ".join(f"{name}={rate:.4f}" for name, rate in q["detection_rate"].items())
        lines.append(f"Detection rate: {rates}")
        lines.append(f"Q={q['statistic']:.4f}, df={q['degrees_of_freedom']}, p={q['p_value']:.4f}")
        lines.append("")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    variant_results = [_run_variant(variant) for variant in MODEL_SETS]

    (OUTPUT_ROOT / "architecture_significance.json").write_text(
        json.dumps(
            {
                "lesion_target": LESION_TARGET,
                "wilcoxon_method": "scipy.stats.wilcoxon, zero_method=wilcox, two-sided",
                "cochrans_q_method": "cochrans_q_test (this package), chi-square p-value",
                "multiple_testing": "Benjamini-Hochberg FDR across the 9 Wilcoxon tests per view per variant",
                "variants": variant_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = ["# Architecture-comparison significance: single-task vs multi-task-head vs multi-task-decoder", ""]
    lines.append("Malignant lesion target, held-out test split, plain nnU-Net and nnU-Net+CBAM variants.")
    lines.append("")
    for variant_result in variant_results:
        _write_variant_markdown(lines, variant_result)
    (OUTPUT_ROOT / "architecture_significance.md").write_text("\n".join(lines), encoding="utf-8")
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
