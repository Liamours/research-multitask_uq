"""Run complete-map PGUQ for A1 lesion models and benign/malignant targets only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


from wbbs_lguq.evaluation import (  # noqa: E402
    PixelMapRecordStore,
    PixelFilteringSummary,
    RunMetadata,
    calibrate_pixel_maps_from_validation,
    evaluate_pixel_map_records,
    load_wbbs_split_cases,
    run_wbbs_pixel_split,
    write_pixel_calibration,
    write_pixel_filtering_records,
    write_pixel_summary,
)
from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import AggregateMetrics  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.pguq import PGUQPixelCalibration  # noqa: E402
from wbbs_lguq.paths import NNUNET_RAW, WBBS_FILTERING


RAW_DATA_ROOT = NNUNET_RAW
MODEL_NAMES = ("nnunet_single", "nnunetcbam_single")
CONFIGURATIONS = tuple(
    (view, lesion_target)
    for view in ("anterior", "posterior")
    for lesion_target in ("benign", "malignant")
)


class _OverallProgress:
    """A single cross-model tqdm/status tracker for complete PGUQ maps."""

    def __init__(self, *, completed_cases: int, total_cases: int) -> None:
        self.completed_cases = completed_cases
        self.total_cases = total_cases
        self.reporter = CaseProgressReporter(
            status_path=WBBS_FILTERING / "pguq_nnunet_single_benign_malignant_status.json",
            label="pguq:a1-benign-malignant",
            total_cases=total_cases,
            completed_cases=completed_cases,
        )

    def on_case_start(self, scope: str, case_id: str) -> None:
        self.reporter.on_case_start(
            f"{scope}:{case_id}", self.completed_cases, self.total_cases
        )

    def on_case_complete(self, scope: str, case_id: str) -> None:
        self.completed_cases += 1
        self.reporter.on_case_complete(
            f"{scope}:{case_id}", self.completed_cases, self.total_cases
        )

    def close(self, *, successful: bool) -> None:
        self.reporter.close(successful=successful)


def _raw_dataset(spec) -> Path:
    path = RAW_DATA_ROOT / spec.dataset_name
    if not path.is_dir():
        raise FileNotFoundError(f"Missing raw dataset for {spec.name}: {path}")
    return path


def _root(spec) -> Path:
    return WBBS_FILTERING / spec.name / "pguq"


def _store(spec, raw_dataset: Path, split: str, view: str, lesion_target: str) -> PixelMapRecordStore:
    return PixelMapRecordStore(
        _root(spec) / split / view / lesion_target,
        RunMetadata(
            method="pguq",
            split=split,  # type: ignore[arg-type]
            model_name=spec.name,
            checkpoint_path=str(spec.checkpoint_path),
            plans_path=str(spec.plans_path),
            raw_dataset=str(raw_dataset),
            view=view,  # type: ignore[arg-type]
            lesion_target=lesion_target,  # type: ignore[arg-type]
            target_name="decoder.block_6",
            connectivity=8,
            pguq_region_reduction="pixel",
        ),
    )


def _load_calibration(path: Path) -> PGUQPixelCalibration:
    try:
        return PGUQPixelCalibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen PGUQ calibration: {path}") from error


def _load_summary(path: Path) -> PixelFilteringSummary:
    """Read a finalized result without loading every full-resolution pixel map."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return PixelFilteringSummary(
            case_count=int(payload["case_count"]),
            before=AggregateMetrics(**payload["before"]),
            after=AggregateMetrics(**payload["after"]),
            false_positive_regions_before=int(payload["false_positive_regions_before"]),
            false_positive_regions_after=int(payload["false_positive_regions_after"]),
            false_positives_per_case_before=float(payload["false_positives_per_case_before"]),
            false_positives_per_case_after=float(payload["false_positives_per_case_after"]),
            baseline_prediction_pixels=int(payload["baseline_prediction_pixels"]),
            candidate_pixels=int(payload["candidate_pixels"]),
            kept_pixels=int(payload["kept_pixels"]),
            removed_pixels=int(payload["removed_pixels"]),
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid finalized PGUQ summary: {path}") from error


def _score_and_evaluate(
    *,
    spec,
    raw_dataset: Path,
    split: str,
    view: str,
    lesion_target: str,
    calibration: PGUQPixelCalibration | None,
    vjp_batch_size: int,
    overall_progress: _OverallProgress,
):
    store = _store(spec, raw_dataset, split, view, lesion_target)
    summary_path = store.run_directory / "summary.json"
    # Reuse an auditable final result on restart. Loading all tensor maps just
    # to reproduce an already-written summary is slow and does not add safety.
    if calibration is not None and summary_path.is_file() and (store.run_directory / "filtered_records.jsonl").is_file():
        return calibration, _load_summary(summary_path)
    case_count = len(load_wbbs_split_cases(raw_dataset, split))
    progress = CaseProgressReporter(
        status_path=store.run_directory / "status.json",
        label=f"pguq:{spec.name}:{split}:{view}:{lesion_target}",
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
        records = run_wbbs_pixel_split(
            spec=spec,
            raw_dataset=raw_dataset,
            store=store,
            device="cuda",
            vjp_batch_size=vjp_batch_size,
            on_case_start=on_case_start,
            on_case_complete=on_case_complete,
        )
        if calibration is None:
            if split != "val":
                raise ValueError("Only validation may create a PGUQ calibration.")
            calibration = calibrate_pixel_maps_from_validation(records)
            write_pixel_calibration(store.run_directory / "calibration.json", calibration)
        results, summary = evaluate_pixel_map_records(records, calibration, connectivity=8)
        write_pixel_filtering_records(store.run_directory / "filtered_records.jsonl", results)
        write_pixel_summary(summary_path, summary)
        progress.close(successful=True)
        return calibration, summary
    except BaseException:
        progress.close(successful=False)
        raise


def _write_test_summary(spec, rows: list[dict[str, object]]) -> None:
    path = _root(spec) / "test_performance_before_after.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _completed_case_count(spec, raw_dataset: Path) -> int:
    return sum(
        len(list((_store(spec, raw_dataset, split, view, target).case_directory).glob("*.pt")))
        for split in ("val", "test")
        for view, target in CONFIGURATIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--vjp-batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.vjp_batch_size <= 0:
        parser.error("--vjp-batch-size must be positive.")

    specs = tuple(get_wbbs_model_spec(name) for name in MODEL_NAMES)
    raw_datasets = {spec.name: _raw_dataset(spec) for spec in specs}
    total_cases = sum(
        len(CONFIGURATIONS)
        * sum(len(load_wbbs_split_cases(raw_datasets[spec.name], split)) for split in ("val", "test"))
        for spec in specs
    )
    completed_cases = sum(_completed_case_count(spec, raw_datasets[spec.name]) for spec in specs)
    overall_progress = _OverallProgress(
        completed_cases=completed_cases,
        total_cases=total_cases,
    )
    try:
        for spec in specs:
            raw_dataset = raw_datasets[spec.name]
            test_rows: list[dict[str, object]] = []
            for view, lesion_target in CONFIGURATIONS:
                val_calibration_path = _root(spec) / "val" / view / lesion_target / "calibration.json"
                val_calibration = (
                    _load_calibration(val_calibration_path)
                    if val_calibration_path.is_file()
                    else None
                )
                val_calibration, _ = _score_and_evaluate(
                    spec=spec,
                    raw_dataset=raw_dataset,
                    split="val",
                    view=view,
                    lesion_target=lesion_target,
                    calibration=val_calibration,
                    vjp_batch_size=args.vjp_batch_size,
                    overall_progress=overall_progress,
                )
                _, test_summary = _score_and_evaluate(
                    spec=spec,
                    raw_dataset=raw_dataset,
                    split="test",
                    view=view,
                    lesion_target=lesion_target,
                    calibration=val_calibration,
                    vjp_batch_size=args.vjp_batch_size,
                    overall_progress=overall_progress,
                )
                test_rows.append(
                    {
                        "view": view,
                        "lesion_target": lesion_target,
                        "case_count": test_summary.case_count,
                        "reference_p95": val_calibration.reference_p95,
                        "dice_before": test_summary.before.dice,
                        "dice_after": test_summary.after.dice,
                        "sensitivity_before": test_summary.before.sensitivity,
                        "sensitivity_after": test_summary.after.sensitivity,
                        "specificity_before": test_summary.before.specificity,
                        "specificity_after": test_summary.after.specificity,
                        "false_positives_per_case_before": test_summary.false_positives_per_case_before,
                        "false_positives_per_case_after": test_summary.false_positives_per_case_after,
                        "candidate_pixels": test_summary.candidate_pixels,
                        "kept_pixels": test_summary.kept_pixels,
                        "removed_pixels": test_summary.removed_pixels,
                    }
                )
            _write_test_summary(spec, test_rows)
        overall_progress.close(successful=True)
    except BaseException:
        overall_progress.close(successful=False)
        raise


if __name__ == "__main__":
    main()
