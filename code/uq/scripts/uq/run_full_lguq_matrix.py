"""Complete the fixed LGUQ validation/test matrix for all six WBBS models."""

from __future__ import annotations

import csv
import json
from pathlib import Path


from wbbs_lguq.evaluation import (  # noqa: E402
    Calibration,
    CaseRecordStore,
    FilteringSummary,
    RunMetadata,
    calibrate_from_validation,
    evaluate_records,
    load_wbbs_split_cases,
    run_wbbs_split,
    write_calibration,
    write_filtering_records,
    write_summary,
)
from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import AggregateMetrics  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.paths import NNUNET_RAW, WBBS_FILTERING


RAW_DATA_ROOT = NNUNET_RAW
MODEL_NAMES = (
    "nnunet_multihead",
    "nnunet_single",
    "nnunetcbam_single",
    "nnunetcbam_multihead",
    "nnunet_multidecoder",
    "a3_dual_decoder_cbam",
)
CONFIGURATIONS = tuple(
    (view, lesion_target)
    for view in ("anterior", "posterior")
    for lesion_target in ("any", "benign", "malignant")
)


class _OverallProgress:
    def __init__(self, *, completed_cases: int, total_cases: int) -> None:
        self.completed_cases = completed_cases
        self.total_cases = total_cases
        self.reporter = CaseProgressReporter(
            status_path=WBBS_FILTERING / "lguq_full_matrix_status.json",
            label="lguq:full-matrix",
            total_cases=total_cases,
            completed_cases=completed_cases,
        )

    def on_case_start(self, scope: str, case_id: str) -> None:
        self.reporter.on_case_start(f"{scope}:{case_id}", self.completed_cases, self.total_cases)

    def on_case_complete(self, scope: str, case_id: str) -> None:
        self.completed_cases += 1
        self.reporter.on_case_complete(f"{scope}:{case_id}", self.completed_cases, self.total_cases)

    def close(self, *, successful: bool) -> None:
        self.reporter.close(successful=successful)


def _raw_dataset(spec) -> Path:
    path = RAW_DATA_ROOT / spec.dataset_name
    if not path.is_dir():
        raise FileNotFoundError(f"Missing raw dataset for {spec.name}: {path}")
    return path


def _target_name(spec) -> str:
    return "lesion_decoder.block_6" if spec.topology == "dual_decoder" else "decoder.block_6"


def _store(spec, raw_dataset: Path, split: str, view: str, lesion_target: str) -> CaseRecordStore:
    return CaseRecordStore(
        WBBS_FILTERING / spec.name / "lguq" / split / view / lesion_target,
        RunMetadata(
            method="lguq",
            split=split,  # type: ignore[arg-type]
            model_name=spec.name,
            checkpoint_path=str(spec.checkpoint_path),
            plans_path=str(spec.plans_path),
            raw_dataset=str(raw_dataset),
            view=view,  # type: ignore[arg-type]
            lesion_target=lesion_target,  # type: ignore[arg-type]
            target_name=_target_name(spec),
            connectivity=8,
        ),
    )


def _load_calibration(path: Path) -> Calibration:
    try:
        return Calibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen LGUQ calibration: {path}") from error


def _load_summary(path: Path) -> FilteringSummary:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return FilteringSummary(
            case_count=int(value["case_count"]),
            before=AggregateMetrics(**value["before"]),
            after=AggregateMetrics(**value["after"]),
            false_positive_regions_before=int(value["false_positive_regions_before"]),
            false_positive_regions_after=int(value["false_positive_regions_after"]),
            false_positives_per_case_before=float(value["false_positives_per_case_before"]),
            false_positives_per_case_after=float(value["false_positives_per_case_after"]),
            predicted_regions_before=int(value["predicted_regions_before"]),
            kept_regions=int(value["kept_regions"]),
            removed_regions=int(value["removed_regions"]),
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid LGUQ summary: {path}") from error


def _run_or_reuse(
    *, spec, raw_dataset: Path, split: str, view: str, lesion_target: str,
    calibration: Calibration | None, overall_progress: _OverallProgress,
) -> tuple[Calibration, FilteringSummary]:
    store = _store(spec, raw_dataset, split, view, lesion_target)
    run_directory = store.run_directory
    summary_path = run_directory / "summary.json"
    if calibration is not None and summary_path.is_file() and (run_directory / "filtered_records.jsonl").is_file():
        return calibration, _load_summary(summary_path)

    total = len(load_wbbs_split_cases(raw_dataset, split))
    progress = CaseProgressReporter(
        status_path=run_directory / "status.json",
        label=f"lguq:{spec.name}:{split}:{view}:{lesion_target}",
        total_cases=total,
        completed_cases=len(store.completed_case_ids()),
    )
    scope = f"{spec.name}:{split}:{view}:{lesion_target}"
    try:
        records = run_wbbs_split(
            spec=spec,
            raw_dataset=raw_dataset,
            store=store,
            device="cuda",
            on_case_start=lambda case_id, completed, total_cases: (
                progress.on_case_start(case_id, completed, total_cases),
                overall_progress.on_case_start(scope, case_id),
            ),
            on_case_complete=lambda case_id, completed, total_cases: (
                progress.on_case_complete(case_id, completed, total_cases),
                overall_progress.on_case_complete(scope, case_id),
            ),
        )
        if calibration is None:
            if split != "val":
                raise ValueError("Only validation may create an LGUQ calibration.")
            calibration = calibrate_from_validation(records)
            write_calibration(run_directory / "calibration.json", calibration)
        results, summary = evaluate_records(records, calibration)
        write_filtering_records(run_directory / "filtered_records.jsonl", results)
        write_summary(summary_path, summary)
        progress.close(successful=True)
        return calibration, summary
    except BaseException:
        progress.close(successful=False)
        raise


def _completed_case_count(spec, raw_dataset: Path) -> int:
    return sum(
        len(_store(spec, raw_dataset, split, view, target).completed_case_ids())
        for split in ("val", "test")
        for view, target in CONFIGURATIONS
    )


def _write_test_table(spec, rows: list[dict[str, object]]) -> None:
    path = WBBS_FILTERING / spec.name / "lguq" / "test_performance_before_after.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_calibration_failure(
    *, spec, raw_dataset: Path, view: str, target: str, error: ValueError
) -> dict[str, object]:
    """Persist an explicit protocol failure; never derive calibration from test data."""
    val_store = _store(spec, raw_dataset, "val", view, target)
    payload = {
        "state": "calibration_failed",
        "reason": str(error),
        "model": spec.name,
        "split": "val",
        "view": view,
        "lesion_target": target,
        "target_name": _target_name(spec),
        "completed_validation_cases": len(val_store.completed_case_ids()),
        "policy": "No test filtering or test-label-derived calibration was performed.",
    }
    (val_store.run_directory / "calibration_failure.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    test_directory = WBBS_FILTERING / spec.name / "lguq" / "test" / view / target
    test_directory.mkdir(parents=True, exist_ok=True)
    (test_directory / "blocked_by_calibration_failure.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    specs = tuple(get_wbbs_model_spec(name) for name in MODEL_NAMES)
    datasets = {spec.name: _raw_dataset(spec) for spec in specs}
    total_cases = sum(
        len(CONFIGURATIONS) * sum(len(load_wbbs_split_cases(datasets[spec.name], split)) for split in ("val", "test"))
        for spec in specs
    )
    overall = _OverallProgress(
        completed_cases=sum(_completed_case_count(spec, datasets[spec.name]) for spec in specs),
        total_cases=total_cases,
    )
    calibration_failures: list[dict[str, object]] = []
    try:
        for spec in specs:
            test_rows: list[dict[str, object]] = []
            for view, target in CONFIGURATIONS:
                val_directory = WBBS_FILTERING / spec.name / "lguq" / "val" / view / target
                calibration_path = val_directory / "calibration.json"
                failure_path = val_directory / "calibration_failure.json"
                if failure_path.is_file():
                    calibration_failures.append(json.loads(failure_path.read_text(encoding="utf-8")))
                    continue
                calibration = _load_calibration(calibration_path) if calibration_path.is_file() else None
                try:
                    calibration, _ = _run_or_reuse(
                        spec=spec, raw_dataset=datasets[spec.name], split="val", view=view,
                        lesion_target=target, calibration=calibration, overall_progress=overall,
                    )
                except ValueError as error:
                    if "no true-positive predicted regions" not in str(error):
                        raise
                    calibration_failures.append(
                        _write_calibration_failure(
                            spec=spec, raw_dataset=datasets[spec.name], view=view, target=target, error=error
                        )
                    )
                    continue
                _, summary = _run_or_reuse(
                    spec=spec, raw_dataset=datasets[spec.name], split="test", view=view,
                    lesion_target=target, calibration=calibration, overall_progress=overall,
                )
                test_rows.append({
                    "view": view, "lesion_target": target, "case_count": summary.case_count,
                    "reference_score_count": calibration.reference_score_count,
                    "reference_p95": calibration.reference_p95, "threshold": calibration.threshold,
                    "dice_before": summary.before.dice, "dice_after": summary.after.dice,
                    "sensitivity_before": summary.before.sensitivity, "sensitivity_after": summary.after.sensitivity,
                    "specificity_before": summary.before.specificity, "specificity_after": summary.after.specificity,
                    "false_positive_regions_before": summary.false_positive_regions_before,
                    "false_positive_regions_after": summary.false_positive_regions_after,
                    "false_positives_per_case_before": summary.false_positives_per_case_before,
                    "false_positives_per_case_after": summary.false_positives_per_case_after,
                    "predicted_regions_before": summary.predicted_regions_before,
                    "kept_regions": summary.kept_regions, "removed_regions": summary.removed_regions,
                })
            if test_rows:
                _write_test_table(spec, test_rows)
        failure_report = WBBS_FILTERING / "lguq_full_matrix_calibration_failures.json"
        failure_report.write_text(json.dumps(calibration_failures, indent=2), encoding="utf-8")
        overall.close(successful=not calibration_failures)
    except BaseException:
        overall.close(successful=False)
        raise


if __name__ == "__main__":
    main()
