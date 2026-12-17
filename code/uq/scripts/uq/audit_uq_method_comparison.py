"""Cross-check the method-comparison pipeline against independently produced artifacts.

A check that runs on no data is a failure, not a pass. Every check reports how
many configurations it actually executed on, and the script exits non-zero when
any check executed zero times, so a wrong path or a half-finished run cannot
print green.

Checks are labelled by how much they prove. A check that recomputes a value with
the same functions that produced it can only detect later corruption, not an
error in the pipeline, and is marked as such.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json

import numpy as np


from wbbs_lguq.common import normalize_scores  # noqa: E402
from wbbs_lguq.evaluation.comparison import (  # noqa: E402
    METHODS,
    MODEL_NAMES,
    TARGETS,
    VIEWS,
    flatten_scores,
    load_configuration,
    read_jsonl,
)
from wbbs_lguq.evaluation.discrimination import (  # noqa: E402
    percentile_95,
    region_fpr_at_tpr,
    region_roc_auc,
)
from wbbs_lguq.evaluation.wbbs_filtering import (  # noqa: E402
    Calibration,
    WBBSCaseRecord,
    calibrate_from_validation,
    evaluate_records,
)
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

FILTERING_ROOT = WBBS_FILTERING
COMPARISON_CSV = EVALUATIONS / "uq_method_comparison" / "method_comparison.csv"
TOLERANCE = 1e-9


@dataclass
class CheckResult:
    problems: list[str]
    executed: int


def _cross_implementation_percentile(model: str, view: str, target: str) -> CheckResult:
    """numpy percentile_95 against the package's torch normalize_scores. Independent."""
    path = FILTERING_ROOT / model / "lguq" / "val" / view / target / "records.jsonl"
    if not path.is_file():
        return CheckResult([], 0)
    reference = [
        float(region["raw_score"])
        for record in read_jsonl(path)
        for region in record["regions"]
        if int(region["ground_truth_overlap_pixels"]) > 0
    ]
    if not reference:
        return CheckResult([], 0)
    mine = percentile_95(reference)
    package = 1.0 / normalize_scores([1.0], reference)[0]
    if abs(mine - package) > TOLERANCE * max(1.0, abs(package)):
        return CheckResult([f"{model}/{view}/{target}: percentile_95 {mine!r} != normalize_scores {package!r}"], 1)
    return CheckResult([], 1)


def _frozen_calibration_unchanged(model: str, view: str, target: str) -> CheckResult:
    """Recomputed P95 against the frozen calibration.json. Detects later drift only."""
    stored_path = FILTERING_ROOT / model / "lguq" / "val" / view / target / "calibration.json"
    records_path = FILTERING_ROOT / model / "lguq" / "val" / view / target / "records.jsonl"
    if not stored_path.is_file() or not records_path.is_file():
        return CheckResult([], 0)
    stored = Calibration(**json.loads(stored_path.read_text(encoding="utf-8")))
    reference = [
        float(region["raw_score"])
        for record in read_jsonl(records_path)
        for region in record["regions"]
        if int(region["ground_truth_overlap_pixels"]) > 0
    ]
    if not reference:
        return CheckResult([], 0)
    problems: list[str] = []
    mine = percentile_95(reference)
    if abs(mine - stored.reference_p95) > TOLERANCE * max(1.0, abs(stored.reference_p95)):
        problems.append(f"{model}/{view}/{target}: P95 {mine!r} != stored {stored.reference_p95!r}")
    if stored.reference_score_count != len(reference):
        problems.append(
            f"{model}/{view}/{target}: pool size {len(reference)} != stored {stored.reference_score_count}"
        )
    return CheckResult(problems, 1)


def _lguq_row_matches_stored_summary(rows: list[dict], model: str, view: str, target: str) -> CheckResult:
    """Comparison CSV against summary.json written by a different pipeline. Independent."""
    summary_path = FILTERING_ROOT / model / "lguq" / "test" / view / target / "summary.json"
    if not summary_path.is_file():
        return CheckResult([], 0)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    matching = [
        row
        for row in rows
        if row["model"] == model
        and row["view"] == view
        and row["lesion_target"] == target
        and row["method"] == "lguq"
    ]
    if len(matching) != 1:
        return CheckResult([f"{model}/{view}/{target}: expected one LGUQ row, found {len(matching)}"], 1)
    row = matching[0]
    problems: list[str] = []
    for label, mine, stored in (
        ("dice_before", float(row["dice_before"]), float(summary["before"]["dice"])),
        ("dice_after", float(row["dice_after"]), float(summary["after"]["dice"])),
        ("sensitivity_before", float(row["sensitivity_before"]), float(summary["before"]["sensitivity"])),
        ("sensitivity_after", float(row["sensitivity_after"]), float(summary["after"]["sensitivity"])),
        ("specificity_before", float(row["specificity_before"]), float(summary["before"]["specificity"])),
        ("specificity_after", float(row["specificity_after"]), float(summary["after"]["specificity"])),
        (
            "fp_per_case_before",
            float(row["fp_regions_per_case_before"]),
            float(summary["false_positives_per_case_before"]),
        ),
        (
            "fp_per_case_after",
            float(row["fp_regions_per_case_after"]),
            float(summary["false_positives_per_case_after"]),
        ),
    ):
        if abs(mine - stored) > 1e-6:
            problems.append(f"{model}/{view}/{target}: {label} {mine!r} != stored {stored!r}")
    return CheckResult(problems, 1)


def _stored_records_still_reproduce_summary(model: str, view: str, target: str) -> CheckResult:
    """Package evaluate_records against summary.json. Same code path, so drift only."""
    validation = FILTERING_ROOT / model / "lguq" / "val" / view / target / "records.jsonl"
    test = FILTERING_ROOT / model / "lguq" / "test" / view / target / "records.jsonl"
    summary_path = FILTERING_ROOT / model / "lguq" / "test" / view / target / "summary.json"
    if not (validation.is_file() and test.is_file() and summary_path.is_file()):
        return CheckResult([], 0)
    calibration = calibrate_from_validation(
        [WBBSCaseRecord.from_dict(value) for value in read_jsonl(validation)]
    )
    _, summary = evaluate_records(
        [WBBSCaseRecord.from_dict(value) for value in read_jsonl(test)], calibration
    )
    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    problems = []
    if abs(summary.before.dice - float(stored["before"]["dice"])) > 1e-6:
        problems.append(f"{model}/{view}/{target}: before-dice drifted from stored summary")
    if abs(summary.after.dice - float(stored["after"]["dice"])) > 1e-6:
        problems.append(f"{model}/{view}/{target}: after-dice drifted from stored summary")
    return CheckResult(problems, 1)


def _records_self_consistent(model: str, split: str, view: str, target: str) -> CheckResult:
    """Overlap matrix against per-region and per-case totals. Independent, narrow."""
    baseline_path = FILTERING_ROOT / model / "baselines" / split / view / target / "records.jsonl"
    if not baseline_path.is_file():
        return CheckResult([], 0)
    problems: list[str] = []
    for record in read_jsonl(baseline_path):
        case_id = str(record["case_id"])
        regions = record["regions"]
        scope = f"{model}/{split}/{view}/{target}/{case_id}"
        if [int(region["region_id"]) for region in regions] != list(range(1, len(regions) + 1)):
            problems.append(f"{scope}: region IDs are not 1..N in order")
        truth_ids = {int(item["ground_truth_id"]) for item in record["ground_truth_regions"]}
        if truth_ids and truth_ids != set(range(1, len(truth_ids) + 1)):
            problems.append(f"{scope}: ground-truth IDs are not 1..M")
        per_region: dict[int, int] = {}
        for item in record["overlaps"]:
            per_region[int(item["region_id"])] = per_region.get(int(item["region_id"]), 0) + int(
                item["overlap_pixels"]
            )
            if int(item["ground_truth_id"]) not in truth_ids:
                problems.append(f"{scope}: overlap references an unknown ground-truth component")
        for region in regions:
            region_id = int(region["region_id"])
            area = int(region["area"])
            total = int(region["ground_truth_overlap_pixels"])
            if area <= 0:
                problems.append(f"{scope}: region {region_id} has area {area}")
            if not 0 <= total <= area:
                problems.append(f"{scope}: region {region_id} overlap {total} outside area {area}")
            if per_region.get(region_id, 0) != total:
                problems.append(
                    f"{scope}: region {region_id} overlap matrix sums to "
                    f"{per_region.get(region_id, 0)} but total is {total}"
                )
            if abs(float(region["inverse_area"]) - 1.0 / area) > 1e-12:
                problems.append(f"{scope}: region {region_id} inverse_area is stale")
            for key in ("mean_normalized_entropy", "one_minus_mean_max_softmax"):
                value = float(region[key])
                if not 0.0 <= value <= 1.0:
                    problems.append(f"{scope}: {key} {value} outside [0, 1]")
        if sum(int(region["ground_truth_overlap_pixels"]) for region in regions) > int(
            record["ground_truth_pixels"]
        ):
            problems.append(f"{scope}: region overlaps exceed ground-truth pixels")
    return CheckResult(problems, 1)


def _csv_discrimination_recomputed(rows: list[dict], model: str, view: str, target: str) -> CheckResult:
    """Every CSV AUC and FPR95, for every method, against an independent recomputation.

    Covers the three baseline methods, which no other check touches.
    """
    test = load_configuration(FILTERING_ROOT, model, "test", view, target)
    if test is None:
        return CheckResult([], 0)
    problems: list[str] = []
    executed = 0
    for method in METHODS:
        matching = [
            row
            for row in rows
            if row["model"] == model
            and row["view"] == view
            and row["lesion_target"] == target
            and row["method"] == method
            and row["region_auc"]
        ]
        if not matching:
            continue
        scores, labels = flatten_scores(test, method)
        if not scores or all(labels) or not any(labels):
            continue
        executed += 1
        values = np.asarray(scores, dtype=np.float64)
        flags = np.asarray(labels, dtype=bool)
        true_positive = values[flags]
        false_positive = values[~flags]
        comparison = false_positive[:, None] - true_positive[None, :]
        brute_force = float((comparison > 0).sum() + 0.5 * (comparison == 0).sum()) / (
            false_positive.size * true_positive.size
        )
        if abs(region_roc_auc(values, flags) - brute_force) > 1e-9:
            problems.append(f"{model}/{view}/{target}/{method}: region_roc_auc != brute force")
        if abs(float(matching[0]["region_auc"]) - brute_force) > 1e-9:
            problems.append(
                f"{model}/{view}/{target}/{method}: CSV region_auc {matching[0]['region_auc']} "
                f"!= brute force {brute_force!r}"
            )
        rate, threshold = region_fpr_at_tpr(values, flags, 0.95)
        retained = float(np.mean(true_positive <= threshold))
        if retained < 0.95 - 1e-12:
            problems.append(
                f"{model}/{view}/{target}/{method}: FPR95 threshold retains {retained:.4f} of true positives"
            )
        independent = float(np.mean(false_positive <= threshold))
        if abs(float(matching[0]["region_fpr95"]) - independent) > 1e-9:
            problems.append(
                f"{model}/{view}/{target}/{method}: CSV region_fpr95 {matching[0]['region_fpr95']} != {independent!r}"
            )
    return CheckResult(problems, executed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    with COMPARISON_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    checks: list[tuple[str, str, object]] = [
        ("independent", "percentile_95 matches the package normalize_scores", _cross_implementation_percentile),
        ("drift only", "recomputed P95 matches frozen calibration.json", _frozen_calibration_unchanged),
        ("independent", "LGUQ CSV row matches summary.json from the other pipeline", None),
        ("drift only", "stored records still reproduce summary.json", _stored_records_still_reproduce_summary),
        ("independent", "baseline records are self-consistent (val and test)", None),
        ("independent", "every CSV AUC and FPR95 matches brute-force recomputation", None),
    ]

    failures = 0
    for kind, label, function in checks:
        problems: list[str] = []
        executed = 0
        for model in args.models:
            for view in VIEWS:
                for target in TARGETS:
                    if label.startswith("LGUQ CSV row"):
                        result = _lguq_row_matches_stored_summary(rows, model, view, target)
                    elif label.startswith("baseline records"):
                        result = CheckResult([], 0)
                        for split in ("val", "test"):
                            partial = _records_self_consistent(model, split, view, target)
                            result.problems.extend(partial.problems)
                            result.executed += partial.executed
                    elif label.startswith("every CSV AUC"):
                        result = _csv_discrimination_recomputed(rows, model, view, target)
                    else:
                        result = function(model, view, target)  # type: ignore[misc]
                    problems.extend(result.problems)
                    executed += result.executed
        if executed == 0:
            status = "NO DATA"
            failures += 1
        elif problems:
            status = f"FAIL ({len(problems)})"
            failures += 1
        else:
            status = "PASS"
        log.info(f"{status:12s} [{kind:12s}] {label} [{executed} executed]")
        for problem in problems[:10]:
            log.info(f"             {problem}")

    log.info("")
    if failures:
        log.info(f"AUDIT FAILED: {failures} check(s) failed or ran on no data.")
        raise SystemExit(1)
    log.info("AUDIT PASSED")


if __name__ == "__main__":
    main()
