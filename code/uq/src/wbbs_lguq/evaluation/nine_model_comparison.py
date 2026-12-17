"""Compare every UQ method across all nine trained models.

Run as a module so it stays inside the UQ lane:

    python -m wbbs_lguq.evaluation.nine_model_comparison

Region-level discrimination is the primary comparison: ROC AUC and FPR95 for
separating true-positive from false-positive predicted regions. Both are
threshold-free, so they compare the scores themselves rather than the effect of
one frozen operating point.

Dice change is reported but never as the headline, and always split by whether
the case contains a lesion of the selected class. Roughly a third of case-units
per configuration contain none, and Dice is 1.0 when a prediction and its ground
truth are both empty, so an overall Dice change mostly counts how many
lesion-free images were cleared. `baseline-comparison-results.md` records the
measurement behind that.

Methods needing a fitted statistic are fitted on validation and applied to test,
the same split that supplies the P95 filtering reference, so no test information
enters any score.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from tqdm import tqdm

from wbbs_lguq.evaluation.comparison import (
    CaseRegions,
    evaluate_keep,
    lesion_precision_recall_f1,
    read_jsonl,
    quantile_keep,
    validation_reference_quantile,
)
from wbbs_lguq.evaluation.discrimination import region_discrimination
from wbbs_lguq.evaluation.fitted_scores import (
    MahalanobisScore,
    MetaSegClassifier,
    StandardizedMaxLogit,
)
from wbbs_lguq.paths import ANALYSES, WBBS_FILTERING

FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = ANALYSES / "evaluations" / "uq_method_comparison"

MODEL_ORDER = (
    ("nnunet", "nnunet_single", "nnU-Net, single-task"),
    ("nnunet", "nnunetcbam_single", "nnU-Net + CBAM, single-task"),
    ("nnunet", "nnunet_multihead", "nnU-Net, multi-task-head"),
    ("nnunet", "nnunetcbam_multihead", "nnU-Net + CBAM, multi-task-head"),
    ("nnunet", "nnunet_multidecoder", "nnU-Net, multi-task-decoder"),
    # nnU-Net + CBAM, multi-task-decoder: sourced from the retrained checkpoint
    # (nnunetcbam_multidecoder), not the original failed run, per the project owner's full-
    # replacement decision (context/general/retrain-default-swap-status.md). The label stays the
    # architecture's prose name; only the middle element, which every load_method_records/
    # load_pguq_scores call below uses as the output/wbbs_filtering/<model>/methods/ path key, points
    # at the retrain. Still nine slots, not a tenth model. The original's own data is untouched on
    # disk (output/wbbs_filtering/a3_dual_decoder_cbam/), just no longer read by this module, method_
    # significance.py, or operating_curves.py, both of which import this same tuple.
    ("nnunet", "nnunetcbam_multidecoder", "nnU-Net + CBAM, multi-task-decoder"),
    ("segformer", "segformer_single", "SegFormer, single-task"),
    ("segformer", "segformer_multihead", "SegFormer, multi-task-head"),
    ("segformer", "segformer_multidecoder", "SegFormer, multi-task-decoder"),
)
VIEWS = ("anterior", "posterior")
TARGETS = ("benign", "malignant")

DIRECT_METHODS = (
    "lguq",
    "one_minus_mean_max_softmax",
    "mean_normalized_entropy",
    "inverse_area",
    "tta_variance",
    "tta_predictive_entropy",
)
FITTED_METHODS = ("standardized_max_logit", "mahalanobis", "metaseg")
# Pixel-wise gradient UQ region scores come from separately stored pixel maps and exist only where
# those maps were computed, so they are optional per configuration.
PGUQ_METHODS = ("pguq_mean", "pguq_max", "pguq_sum")
# Fitted on validation true-positive and false-positive labels. The rest fit
# nothing supervised, so a ranking spanning both is comparing across that gap.
SUPERVISED_METHODS = frozenset({"metaseg", "standardized_max_logit"})
ALL_METHODS = (*DIRECT_METHODS, *FITTED_METHODS, *PGUQ_METHODS)
METHOD_LABELS = {
    "lguq": "local gradient UQ",
    "one_minus_mean_max_softmax": "1 - mean max softmax",
    "mean_normalized_entropy": "mean normalized entropy",
    "inverse_area": "inverse region area (control)",
    "tta_variance": "TTA variance",
    "tta_predictive_entropy": "TTA predictive entropy",
    "standardized_max_logit": "standardized max logit",
    "mahalanobis": "Mahalanobis on decoder features",
    "metaseg": "MetaSeg meta-classifier",
    "pguq_mean": "pixel-wise gradient UQ, mean pooling",
    "pguq_max": "pixel-wise gradient UQ, max pooling",
    "pguq_sum": "pixel-wise gradient UQ, sum pooling",
}


def load_pguq_scores(
    model: str, split: str, view: str, target: str, records: Sequence[dict]
) -> dict[str, list[float]]:
    """Pooled pixel-wise gradient UQ region scores aligned to the method records, or empty if absent."""
    path = FILTERING_ROOT / model / "methods" / split / view / target / "pguq_scores.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("alignment_mismatches"):
        raise RuntimeError(f"Pixel-wise gradient UQ scores are not region-aligned for {path}")
    by_case = payload["scores"]
    pooled: dict[str, list[float]] = {name: [] for name in PGUQ_METHODS}
    for record in records:
        case_id = str(record["case_id"])
        entry = by_case.get(case_id)
        if entry is None:
            return {}
        for name in PGUQ_METHODS:
            values = entry[name.removeprefix("pguq_")]
            if len(values) != len(record["regions"]):
                return {}
            pooled[name].extend(float(value) for value in values)
    return pooled


def _case_from_record(record: dict, scores: dict[str, list[float]]) -> CaseRegions:
    regions = record["regions"]
    return CaseRegions(
        case_id=str(record["case_id"]),
        height=int(record["height"]),
        width=int(record["width"]),
        ground_truth_pixels=int(record["ground_truth_pixels"]),
        areas=[int(region["area"]) for region in regions],
        overlap_totals=[int(region["ground_truth_overlap_pixels"]) for region in regions],
        scores=scores,
        ground_truth_ids=[int(item["ground_truth_id"]) for item in record["ground_truth_regions"]],
        overlaps=[
            (int(item["region_id"]), int(item["ground_truth_id"]), int(item["overlap_pixels"]))
            for item in record["overlaps"]
        ],
    )


def fit_mahalanobis_across_targets(
    validation_by_target: dict[str, Sequence[dict]]
) -> MahalanobisScore | None:
    """Fit one Mahalanobis model over both lesion classes of a model and view.

    Lee et al. score by the smallest distance to any class centroid, which needs
    more than one class to mean anything. Each configuration here filters to a
    single predicted class by construction, so a per-configuration fit sees one
    centroid and reduces to a plain atypicality score. Pooling the benign and
    malignant regions of the same model, view and split restores the two
    centroids the method assumes.
    """
    features: list = []
    classes: list = []
    for records in validation_by_target.values():
        features.extend(_pooled(records, "mean_feature"))
        classes.extend(_pooled(records, "predicted_class"))
    if not features or not all(features) or len(set(classes)) < 2:
        return None
    return MahalanobisScore.fit(features, classes)


def load_method_records(model: str, split: str, view: str, target: str) -> list[dict] | None:
    path = FILTERING_ROOT / model / "methods" / split / view / target / "records.jsonl"
    if not path.is_file():
        return None
    return read_jsonl(path)


def _pooled(records: Sequence[dict], key: str) -> list:
    return [region[key] for record in records for region in record["regions"]]


def _labels(records: Sequence[dict]) -> list[bool]:
    return [
        int(region["ground_truth_overlap_pixels"]) > 0
        for record in records
        for region in record["regions"]
    ]


def fit_and_score(
    validation: Sequence[dict],
    test: Sequence[dict],
    mahalanobis_model: MahalanobisScore | None = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]], list[str]]:
    """Fit the three fitted methods on validation, then score both splits."""
    validation_scores: dict[str, list[float]] = {}
    test_scores: dict[str, list[float]] = {}
    unavailable: list[str] = []

    validation_logits = _pooled(validation, "mean_max_logit")
    validation_classes = _pooled(validation, "predicted_class")
    if validation_logits:
        model = StandardizedMaxLogit.fit(validation_logits, validation_classes)
        validation_scores["standardized_max_logit"] = model.score(
            validation_logits, validation_classes
        )
        test_scores["standardized_max_logit"] = model.score(
            _pooled(test, "mean_max_logit"), _pooled(test, "predicted_class")
        )
    else:
        unavailable.append("standardized_max_logit")

    validation_features = _pooled(validation, "mean_feature")
    if validation_features and all(validation_features):
        # Fitted jointly across lesion classes by the caller when possible; see
        # `fit_mahalanobis_across_targets`. Falling back to a single-target fit
        # leaves one predicted class, which collapses the class-conditional
        # Gaussians to a single centroid and measures atypicality rather than
        # correctness.
        model = mahalanobis_model or MahalanobisScore.fit(validation_features, validation_classes)
        validation_scores["mahalanobis"] = model.score(validation_features)
        test_scores["mahalanobis"] = model.score(_pooled(test, "mean_feature"))
    else:
        unavailable.append("mahalanobis")

    validation_metaseg = _pooled(validation, "metaseg_features")
    validation_is_false_positive = [not value for value in _labels(validation)]
    if validation_metaseg and len(set(validation_is_false_positive)) > 1:
        model = MetaSegClassifier.fit(validation_metaseg, validation_is_false_positive)
        validation_scores["metaseg"] = model.score(validation_metaseg)
        test_scores["metaseg"] = model.score(_pooled(test, "metaseg_features"))
    else:
        unavailable.append("metaseg")

    return validation_scores, test_scores, unavailable


def _split_pooled(records: Sequence[dict], pooled: list[float]) -> list[list[float]]:
    """Regroup a pooled per-region list back into per-case lists."""
    grouped: list[list[float]] = []
    cursor = 0
    for record in records:
        count = len(record["regions"])
        grouped.append([float(value) for value in pooled[cursor : cursor + count]])
        cursor += count
    return grouped


def build_cases(
    records: Sequence[dict], fitted: dict[str, list[float]], methods: Sequence[str]
) -> list[CaseRegions]:
    grouped = {name: _split_pooled(records, values) for name, values in fitted.items()}
    cases: list[CaseRegions] = []
    for index, record in enumerate(records):
        scores: dict[str, list[float]] = {}
        for method in methods:
            if method in grouped:
                scores[method] = grouped[method][index]
            elif record["regions"] and method in record["regions"][0]:
                scores[method] = [float(region[method]) for region in record["regions"]]
            elif not record["regions"]:
                scores[method] = []
        cases.append(_case_from_record(record, scores))
    return cases


def compute_method_comparison_rows(
    selected: Sequence[tuple[str, str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Region-discrimination rows for an arbitrary (backend, model, label) list.

    Factored out of ``main`` so a second, smaller model list (the fission-point grid, not yet part
    of the fixed nine-model set below) can reuse the exact same computation instead of a second,
    drifting copy of it. See ``fission_point_comparison.py``.
    """
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for backend, model, label in tqdm(selected, desc="models", unit="model"):
        for view in VIEWS:
            # Mahalanobis needs more than one predicted class to be the method
            # Lee et al. describe, and each configuration holds exactly one, so
            # it is fitted once per model and view over both lesion classes.
            joint_validation = {
                target: records
                for target in TARGETS
                if (records := load_method_records(model, "val", view, target)) is not None
            }
            mahalanobis_model = fit_mahalanobis_across_targets(joint_validation)
            for target in TARGETS:
                validation = load_method_records(model, "val", view, target)
                test = load_method_records(model, "test", view, target)
                if validation is None or test is None:
                    skipped.append(
                        {"model": model, "view": view, "lesion_target": target, "reason": "records missing"}
                    )
                    continue
                if not any(record["regions"] for record in test):
                    skipped.append(
                        {
                            "model": model,
                            "view": view,
                            "lesion_target": target,
                            "reason": "model predicts zero regions on the test split",
                        }
                    )
                    continue
                fitted_validation, fitted_test, unavailable = fit_and_score(
                    validation, test, mahalanobis_model
                )
                for name in unavailable:
                    skipped.append(
                        {
                            "model": model,
                            "view": view,
                            "lesion_target": target,
                            "method": name,
                            "reason": "could not be fitted on validation",
                        }
                    )
                pguq_validation = load_pguq_scores(model, "val", view, target, validation)
                pguq_test = load_pguq_scores(model, "test", view, target, test)
                if pguq_validation and pguq_test:
                    fitted_validation.update(pguq_validation)
                    fitted_test.update(pguq_test)
                available = [
                    method
                    for method in ALL_METHODS
                    if method in fitted_test
                    or any(method in region for record in test for region in record["regions"])
                ]
                validation_cases = build_cases(validation, fitted_validation, available)
                test_cases = build_cases(test, fitted_test, available)

                for method in available:
                    scores = [value for case in test_cases for value in case.scores.get(method, [])]
                    labels = [value > 0 for case in test_cases for value in case.overlap_totals]
                    if not scores or all(labels) or not any(labels):
                        skipped.append(
                            {
                                "model": model,
                                "view": view,
                                "lesion_target": target,
                                "method": method,
                                "reason": "test regions are all one class, discrimination undefined",
                            }
                        )
                        continue
                    discrimination = region_discrimination(scores, labels)
                    reference = validation_reference_quantile(validation_cases, method)
                    row: dict[str, object] = {
                        "backend": backend,
                        "model": model,
                        "model_label": label,
                        "view": view,
                        "lesion_target": target,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "test_regions": len(scores),
                        "test_true_positive_regions": discrimination.true_positive_regions,
                        "test_false_positive_regions": discrimination.false_positive_regions,
                        "region_auc": discrimination.roc_auc,
                        "region_fpr95": discrimination.fpr_at_95_tpr,
                    }
                    if reference is None:
                        row["reference_quantile"] = None
                    else:
                        outcome = evaluate_keep(
                            test_cases, quantile_keep(test_cases, method, reference)
                        )
                        lesion_bearing = outcome.lesion_bearing
                        row["reference_quantile"] = reference
                        row["regions_removed"] = outcome.regions_removed
                        row["dice_change_lesion_bearing"] = (
                            float(
                                (
                                    outcome.dice_after[lesion_bearing]
                                    - outcome.dice_before[lesion_bearing]
                                ).mean()
                            )
                            if lesion_bearing.any()
                            else None
                        )
                        row["lesion_free_cleared_before"] = outcome.cleared_negatives_before
                        row["lesion_free_cleared_after"] = outcome.cleared_negatives_after
                        row["lesion_free_cases"] = outcome.negative_cases
                        _, _, f1_before = lesion_precision_recall_f1(outcome.lesion_counts_before)
                        precision, recall, f1_after = lesion_precision_recall_f1(
                            outcome.lesion_counts_after
                        )
                        row["lesion_f1_before"] = f1_before
                        row["lesion_f1_after"] = f1_after
                        row["lesion_precision_after"] = precision
                        row["lesion_recall_after"] = recall
                    rows.append(row)
    return rows, skipped


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args(argv)
    selected = [entry for entry in MODEL_ORDER if args.models is None or entry[1] in args.models]

    rows, skipped = compute_method_comparison_rows(selected)
    if not rows:
        raise RuntimeError("No configuration produced a row; run scoring_run first.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (OUTPUT_ROOT / "nine_model_methods.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_ROOT / "nine_model_skipped.json").write_text(
        json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8"
    )

    by_method: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), []).append(row)
    covered = sorted({str(row["model"]) for row in rows})
    backends = sorted({str(row["backend"]) for row in rows})
    configuration_count = len({
        (row["model"], row["view"], row["lesion_target"]) for row in rows
    })
    lines = [
        f"# UQ methods across {len(covered)} of 9 models, held-out test split",
        "",
        f"Models covered: {', '.join(covered)}. Backends: {', '.join(backends)}.",
        f"Configurations: {configuration_count}.",
        "",
        "Coverage caveat: the full grid is 9 models x 2 views x 2 lesion classes = 36",
        "configurations. Any model absent from the list above contributes nothing to this table.",
        "",
        "Lesion classes here are benign and malignant only. An earlier four-method comparison",
        "in `method_comparison.csv` also scored the `any` target and therefore had 35",
        "configurations against this table's 23. That difference in the configuration set, not",
        "run-to-run instability, is why a method's mean moves between the two tables; mean",
        "normalized entropy is 0.7362 over the 35-configuration set and 0.7334 over this one.",
        "",
        "Primary comparison is region-level discrimination: how well a score separates",
        "true-positive from false-positive predicted regions, independent of any threshold.",
        "Dice change is reported only for cases that contain a lesion of the selected class,",
        "because on lesion-free cases Dice moves from 0 to 1 when the last region is removed.",
        "",
        "Two methods are supervised and the rest are not. The MetaSeg meta-classifier is a",
        "logistic model fitted on validation regions labelled true positive or false positive,",
        "and standardized max logits fits per-class logit statistics on validation. Local gradient UQ, the",
        "softmax scores, the area control, test-time augmentation and pixel-wise gradient UQ fit nothing",
        "supervised. Any ranking that places a supervised method above an unsupervised one is",
        "comparing across that asymmetry and should say so.",
        "",
        "Means below average the per-configuration AUCs, which weights a configuration with",
        "three regions equally with one holding three thousand. A pooled AUC over all regions",
        "weights by region count and can order methods differently; see the DeLong results",
        "recorded in `context/uq/uq-run-log.md` before drawing an ordering from small gaps.",
        "",
        "## Mean over configurations, by method",
        "",
        "Rows are grouped by how many configurations support them. Methods measured on",
        "different denominators are not directly comparable and are not ranked together.",
        "",
    ]

    def _method_table(methods: Sequence[str], heading: str) -> None:
        present = [(m, by_method.get(m)) for m in methods]
        present = [(m, e) for m, e in present if e]
        if not present:
            return
        counts = sorted({len(e) for _, e in present})
        lines.append(f"### {heading}, {' and '.join(str(c) for c in counts)} configurations")
        lines.append("")
        lines.append("| Method | Supervised | Configurations | Region AUC | FPR95 | Dice change, lesion-bearing |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for method, entries in sorted(
            present, key=lambda item: -float(np.mean([float(e["region_auc"]) for e in item[1]]))
        ):
            aucs = [float(entry["region_auc"]) for entry in entries]
            fprs = [float(entry["region_fpr95"]) for entry in entries]
            deltas = [
                float(entry["dice_change_lesion_bearing"])
                for entry in entries
                if entry.get("dice_change_lesion_bearing") is not None
            ]
            delta_text = f"{np.mean(deltas):+.5f}" if deltas else "n/a"
            supervised = "yes" if method in SUPERVISED_METHODS else "no"
            lines.append(
                f"| {METHOD_LABELS[method]} | {supervised} | {len(entries)} | "
                f"{np.mean(aucs):.4f} | {np.mean(fprs):.4f} | {delta_text} |"
            )
        lines.append("")

    _method_table([*DIRECT_METHODS, *FITTED_METHODS], "Methods measured on every model")
    _method_table(list(PGUQ_METHODS), "Pixel-wise gradient UQ, only where complete pixel maps exist")
    lines.extend(("", "## Region AUC per configuration", "",
                  "| Model | View | Target | " + " | ".join(
                      METHOD_LABELS[m] for m in ALL_METHODS) + " |",
                  "| --- | --- | --- | " + " | ".join(
                      "---:" for _ in ALL_METHODS) + " |"))
    index: dict[tuple[str, str, str, str], float] = {
        (str(row["model"]), str(row["view"]), str(row["lesion_target"]), str(row["method"])): float(
            row["region_auc"]
        )
        for row in rows
    }
    for backend, model, label in selected:
        for view in VIEWS:
            for target in TARGETS:
                cells = []
                for method in ALL_METHODS:
                    value = index.get((model, view, target, method))
                    cells.append("n/a" if value is None else f"{value:.4f}")
                if all(cell == "n/a" for cell in cells):
                    continue
                lines.append(f"| {label} | {view} | {target} | " + " | ".join(cells) + " |")
    if skipped:
        lines.extend(("", "## Skipped", ""))
        for entry in skipped:
            method = f" / {entry['method']}" if "method" in entry else ""
            lines.append(
                f"- {entry['model']} / {entry['view']} / {entry['lesion_target']}{method}: {entry['reason']}"
            )
    (OUTPUT_ROOT / "nine_model_methods.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
