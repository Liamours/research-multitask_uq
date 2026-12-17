"""Run complete-map PGUQ-only and LGUQ->PGUQ over all A2 val/test cases."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import time


from wbbs_lguq.evaluation import (  # noqa: E402
    Calibration,
    PixelMapRecordStore,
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
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.pguq import PGUQPixelCalibration  # noqa: E402
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


RAW_DATASET = NNUNET_LESION_BONE_DATASET
MODEL_ROOT = WBBS_FILTERING / "nnunet_multihead"
LGUQ_ROOT = MODEL_ROOT / "lguq"
PGUQ_ROOT = MODEL_ROOT / "pguq"
COMBINED_ROOT = MODEL_ROOT / "lguq_then_pguq"
CONFIGURATIONS = tuple(
    (view, lesion_target)
    for view in ("anterior", "posterior")
    for lesion_target in ("any", "benign", "malignant")
)
VJP_BATCH_SIZE = int(os.environ.get("PGUQ_VJP_BATCH_SIZE", "1"))
if VJP_BATCH_SIZE <= 0:
    raise ValueError("PGUQ_VJP_BATCH_SIZE must be positive.")


def _wait_for_lguq_test() -> None:
    marker = LGUQ_ROOT / "test" / "performance_before_after.csv"
    while not marker.is_file():
        log.info("WAIT lguq_test_performance=0/1")
        time.sleep(60)


def _load_lguq_calibration(view: str, lesion_target: str) -> Calibration:
    path = LGUQ_ROOT / "val" / view / lesion_target / "calibration.json"
    try:
        return Calibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen LGUQ calibration: {path}") from error


def _load_pguq_calibration(path: Path) -> PGUQPixelCalibration:
    try:
        return PGUQPixelCalibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen PGUQ calibration: {path}") from error


def _store(spec, root: Path, split: str, view: str, lesion_target: str) -> PixelMapRecordStore:
    return PixelMapRecordStore(
        root / split / view / lesion_target,
        RunMetadata(
            method="pguq",
            split=split,  # type: ignore[arg-type]
            model_name=spec.name,
            checkpoint_path=str(spec.checkpoint_path),
            plans_path=str(spec.plans_path),
            raw_dataset=str(RAW_DATASET),
            view=view,  # type: ignore[arg-type]
            lesion_target=lesion_target,  # type: ignore[arg-type]
            target_name="decoder.block_6",
            connectivity=8,
            pguq_region_reduction="pixel",
        ),
    )


def _score_and_evaluate(
    *,
    spec,
    root: Path,
    split: str,
    view: str,
    lesion_target: str,
    pguq_calibration: PGUQPixelCalibration | None,
    lguq_calibration: Calibration | None,
) -> tuple[PGUQPixelCalibration, object]:
    store = _store(spec, root, split, view, lesion_target)
    progress = CaseProgressReporter(
        status_path=store.run_directory / "status.json",
        label=f"{root.name}:{split}:{view}:{lesion_target}",
        total_cases=len(load_wbbs_split_cases(RAW_DATASET, split)),
        completed_cases=len(store.completed_case_ids()),
    )
    log.info(f"START pipeline={root.name} split={split} view={view} target={lesion_target} "
        f"completed={len(store.completed_case_ids())} vjp_batch_size={VJP_BATCH_SIZE}")
    try:
        records = run_wbbs_pixel_split(
            spec=spec,
            raw_dataset=RAW_DATASET,
            store=store,
            device="cuda",
            lguq_calibration=lguq_calibration,
            vjp_batch_size=VJP_BATCH_SIZE,
            on_case_start=progress.on_case_start,
            on_case_complete=progress.on_case_complete,
        )
        if pguq_calibration is None:
            if split != "val":
                raise ValueError("Only validation may create a PGUQ calibration.")
            pguq_calibration = calibrate_pixel_maps_from_validation(records)
            write_pixel_calibration(store.run_directory / "calibration.json", pguq_calibration)
        results, summary = evaluate_pixel_map_records(
            records,
            pguq_calibration,
            connectivity=store.metadata.connectivity,
        )
        write_pixel_filtering_records(store.run_directory / "filtered_records.jsonl", results)
        write_pixel_summary(store.run_directory / "summary.json", summary)
        progress.close(successful=True)
    except BaseException:
        progress.close(successful=False)
        raise
    log.info(f"DONE pipeline={root.name} split={split} view={view} target={lesion_target} "
        f"cases={summary.case_count} p95={pguq_calibration.reference_p95:.6f} "
        f"dice={summary.before.dice:.6f}->{summary.after.dice:.6f} "
        f"fp={summary.false_positive_regions_before}->{summary.false_positive_regions_after}")
    return pguq_calibration, summary


def _lguq_row(view: str, lesion_target: str, calibration: Calibration) -> dict[str, object]:
    path = LGUQ_ROOT / "test" / view / lesion_target / "summary.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Missing LGUQ test summary: {path}") from error
    return {
        "view": view,
        "lesion_target": lesion_target,
        "method": "lguq_only",
        "case_count": summary["case_count"],
        "lguq_reference_p95": calibration.reference_p95,
        "pguq_reference_p95": "",
        "dice_before": summary["before"]["dice"],
        "dice_after": summary["after"]["dice"],
        "sensitivity_before": summary["before"]["sensitivity"],
        "sensitivity_after": summary["after"]["sensitivity"],
        "specificity_before": summary["before"]["specificity"],
        "specificity_after": summary["after"]["specificity"],
        "false_positive_regions_before": summary["false_positive_regions_before"],
        "false_positive_regions_after": summary["false_positive_regions_after"],
        "baseline_prediction_pixels": "",
        "candidate_pixels": "",
        "kept_pixels": "",
        "removed_pixels": "",
    }


def _pixel_row(
    *,
    view: str,
    lesion_target: str,
    method: str,
    summary,
    pguq_calibration: PGUQPixelCalibration,
    lguq_calibration: Calibration | None,
) -> dict[str, object]:
    return {
        "view": view,
        "lesion_target": lesion_target,
        "method": method,
        "case_count": summary.case_count,
        "lguq_reference_p95": "" if lguq_calibration is None else lguq_calibration.reference_p95,
        "pguq_reference_p95": pguq_calibration.reference_p95,
        "dice_before": summary.before.dice,
        "dice_after": summary.after.dice,
        "sensitivity_before": summary.before.sensitivity,
        "sensitivity_after": summary.after.sensitivity,
        "specificity_before": summary.before.specificity,
        "specificity_after": summary.after.specificity,
        "false_positive_regions_before": summary.false_positive_regions_before,
        "false_positive_regions_after": summary.false_positive_regions_after,
        "baseline_prediction_pixels": summary.baseline_prediction_pixels,
        "candidate_pixels": summary.candidate_pixels,
        "kept_pixels": summary.kept_pixels,
        "removed_pixels": summary.removed_pixels,
    }


def _write_comparison(rows: list[dict[str, object]]) -> None:
    path = MODEL_ROOT / "performance_before_after.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    _wait_for_lguq_test()
    spec = get_wbbs_model_spec("nnunet_multihead")
    rows: list[dict[str, object]] = []
    for view, lesion_target in CONFIGURATIONS:
        lguq_calibration = _load_lguq_calibration(view, lesion_target)
        pguq_val_calibration, _ = _score_and_evaluate(
            spec=spec,
            root=PGUQ_ROOT,
            split="val",
            view=view,
            lesion_target=lesion_target,
            pguq_calibration=None,
            lguq_calibration=None,
        )
        combined_val_calibration, _ = _score_and_evaluate(
            spec=spec,
            root=COMBINED_ROOT,
            split="val",
            view=view,
            lesion_target=lesion_target,
            pguq_calibration=None,
            lguq_calibration=lguq_calibration,
        )
        pguq_test_calibration = _load_pguq_calibration(
            PGUQ_ROOT / "val" / view / lesion_target / "calibration.json"
        )
        combined_test_calibration = _load_pguq_calibration(
            COMBINED_ROOT / "val" / view / lesion_target / "calibration.json"
        )
        _, pguq_test_summary = _score_and_evaluate(
            spec=spec,
            root=PGUQ_ROOT,
            split="test",
            view=view,
            lesion_target=lesion_target,
            pguq_calibration=pguq_test_calibration,
            lguq_calibration=None,
        )
        _, combined_test_summary = _score_and_evaluate(
            spec=spec,
            root=COMBINED_ROOT,
            split="test",
            view=view,
            lesion_target=lesion_target,
            pguq_calibration=combined_test_calibration,
            lguq_calibration=lguq_calibration,
        )
        rows.extend(
            (
                _lguq_row(view, lesion_target, lguq_calibration),
                _pixel_row(
                    view=view,
                    lesion_target=lesion_target,
                    method="pguq_only",
                    summary=pguq_test_summary,
                    pguq_calibration=pguq_test_calibration,
                    lguq_calibration=None,
                ),
                _pixel_row(
                    view=view,
                    lesion_target=lesion_target,
                    method="lguq_then_pguq",
                    summary=combined_test_summary,
                    pguq_calibration=combined_test_calibration,
                    lguq_calibration=lguq_calibration,
                ),
            )
        )
        _write_comparison(rows)


if __name__ == "__main__":
    main()
