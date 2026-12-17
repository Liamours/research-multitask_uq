"""Run resumable LGUQ for the exact A1 PGUQ experiment matrix."""

from __future__ import annotations

import argparse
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
MODEL_NAMES = ("nnunet_single", "nnunetcbam_single")
CONFIGURATIONS = tuple(
    (view, lesion_target)
    for view in ("anterior", "posterior")
    for lesion_target in ("benign", "malignant")
)


class _OverallProgress:
    """One persisted tqdm/status tracker across the matched experiment matrix."""

    def __init__(self, *, completed_cases: int, total_cases: int) -> None:
        self.completed_cases = completed_cases
        self.total_cases = total_cases
        self.reporter = CaseProgressReporter(
            status_path=WBBS_FILTERING / "lguq_nnunet_single_benign_malignant_status.json",
            label="lguq:a1-benign-malignant",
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


def _root(spec) -> Path:
    return WBBS_FILTERING / spec.name / "lguq"


def _store(spec, raw_dataset: Path, split: str, view: str, lesion_target: str) -> CaseRecordStore:
    return CaseRecordStore(
        _root(spec) / split / view / lesion_target,
        RunMetadata(
            method="lguq",
            split=split,  # type: ignore[arg-type]
            model_name=spec.name,
            checkpoint_path=str(spec.checkpoint_path),
            plans_path=str(spec.plans_path),
            raw_dataset=str(raw_dataset),
            view=view,  # type: ignore[arg-type]
            lesion_target=lesion_target,  # type: ignore[arg-type]
            target_name="decoder.block_6",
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
        payload = json.loads(path.read_text(encoding="utf-8"))
        return FilteringSummary(
            case_count=int(payload["case_count"]),
            before=AggregateMetrics(**payload["before"]),
            after=AggregateMetrics(**payload["after"]),
            false_positive_regions_before=int(payload["false_positive_regions_before"]),
            false_positive_regions_after=int(payload["false_positive_regions_after"]),
            false_positives_per_case_before=float(payload["false_positives_per_case_before"]),
            false_positives_per_case_after=float(payload["false_positives_per_case_after"]),
            predicted_regions_before=int(payload["predicted_regions_before"]),
            kept_regions=int(payload["kept_regions"]),
            removed_regions=int(payload["removed_regions"]),
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid finalized LGUQ summary: {path}") from error


def _score_and_evaluate(
    *,
    spec,
    raw_dataset: Path,
    split: str,
    view: str,
    lesion_target: str,
    calibration: Calibration | None,
    overall_progress: _OverallProgress,
) -> tuple[Calibration, FilteringSummary]:
    store = _store(spec, raw_dataset, split, view, lesion_target)
    summary_path = store.run_directory / "summary.json"
    if calibration is not None and summary_path.is_file() and (store.run_directory / "filtered_records.jsonl").is_file():
        return calibration, _load_summary(summary_path)

    case_count = len(load_wbbs_split_cases(raw_dataset, split))
    progress = CaseProgressReporter(
        status_path=store.run_directory / "status.json",
        label=f"lguq:{spec.name}:{split}:{view}:{lesion_target}",
        total_cases=case_count,
        completed_cases=len(store.completed_case_ids()),
    )
    scope = f"{spec.name}:{split}:{view}:{lesion_target}"

    def on_case_start(case_id: str, completed_cases: int, total_cases: int) -> None:
        progress.on_case_start(case_id, completed_cases, total_cases)
        overall_progress.on_case_start(scope, case_id)

    def on_case_complete(case_id: str, completed_cases: int, total_cases: int) -> None:
        progress.on_case_complete(case_id, completed_cases, total_cases)
        overall_progress.on_case_complete(scope, case_id)

    try:
        records = run_wbbs_split(
            spec=spec,
            raw_dataset=raw_dataset,
            store=store,
            device="cuda",
            on_case_start=on_case_start,
            on_case_complete=on_case_complete,
        )
        if calibration is None:
            if split != "val":
                raise ValueError("Only validation may create an LGUQ calibration.")
            calibration = calibrate_from_validation(records)
            write_calibration(store.run_directory / "calibration.json", calibration)
        results, summary = evaluate_records(records, calibration)
        write_filtering_records(store.run_directory / "filtered_records.jsonl", results)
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


def _write_test_summary(spec, rows: list[dict[str, object]]) -> None:
    path = _root(spec) / "test_performance_before_after.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.parse_args()

    specs = tuple(get_wbbs_model_spec(name) for name in MODEL_NAMES)
    raw_datasets = {spec.name: _raw_dataset(spec) for spec in specs}
    total_cases = sum(
        len(CONFIGURATIONS) * sum(len(load_wbbs_split_cases(raw_datasets[spec.name], split)) for split in ("val", "test"))
        for spec in specs
    )
    overall_progress = _OverallProgress(
        completed_cases=sum(_completed_case_count(spec, raw_datasets[spec.name]) for spec in specs),
        total_cases=total_cases,
    )
    try:
        for spec in specs:
            raw_dataset = raw_datasets[spec.name]
            test_rows: list[dict[str, object]] = []
            for view, lesion_target in CONFIGURATIONS:
                calibration_path = _root(spec) / "val" / view / lesion_target / "calibration.json"
                calibration = _load_calibration(calibration_path) if calibration_path.is_file() else None
                calibration, _ = _score_and_evaluate(
                    spec=spec,
                    raw_dataset=raw_dataset,
                    split="val",
                    view=view,
                    lesion_target=lesion_target,
                    calibration=calibration,
                    overall_progress=overall_progress,
                )
                _, summary = _score_and_evaluate(
                    spec=spec,
                    raw_dataset=raw_dataset,
                    split="test",
                    view=view,
                    lesion_target=lesion_target,
                    calibration=calibration,
                    overall_progress=overall_progress,
                )
                test_rows.append(
                    {
                        "view": view,
                        "lesion_target": lesion_target,
                        "case_count": summary.case_count,
                        "reference_score_count": calibration.reference_score_count,
                        "reference_p95": calibration.reference_p95,
                        "threshold": calibration.threshold,
                        "dice_before": summary.before.dice,
                        "dice_after": summary.after.dice,
                        "sensitivity_before": summary.before.sensitivity,
                        "sensitivity_after": summary.after.sensitivity,
                        "specificity_before": summary.before.specificity,
                        "specificity_after": summary.after.specificity,
                        "false_positive_regions_before": summary.false_positive_regions_before,
                        "false_positive_regions_after": summary.false_positive_regions_after,
                        "false_positives_per_case_before": summary.false_positives_per_case_before,
                        "false_positives_per_case_after": summary.false_positives_per_case_after,
                        "predicted_regions_before": summary.predicted_regions_before,
                        "kept_regions": summary.kept_regions,
                        "removed_regions": summary.removed_regions,
                    }
                )
            _write_test_summary(spec, test_rows)
        overall_progress.close(successful=True)
    except BaseException:
        overall_progress.close(successful=False)
        raise


if __name__ == "__main__":
    main()
