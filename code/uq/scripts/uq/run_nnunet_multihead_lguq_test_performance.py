"""Wait for frozen A2 LGUQ calibration, then measure held-out before/after performance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time


from wbbs_lguq.evaluation import (  # noqa: E402
    Calibration,
    CaseRecordStore,
    RunMetadata,
    evaluate_records,
    load_wbbs_split_cases,
    run_wbbs_split,
    write_filtering_records,
    write_summary,
)
from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


RAW_DATASET = NNUNET_LESION_BONE_DATASET
VALIDATION_ROOT = WBBS_FILTERING / "nnunet_multihead" / "lguq" / "val"
TEST_ROOT = WBBS_FILTERING / "nnunet_multihead" / "lguq" / "test"
CONFIGURATIONS = tuple(
    (view, lesion_target)
    for view in ("anterior", "posterior")
    for lesion_target in ("any", "benign", "malignant")
)


def _wait_for_calibrations() -> None:
    calibration_paths = [VALIDATION_ROOT / view / target / "calibration.json" for view, target in CONFIGURATIONS]
    while True:
        missing = [path for path in calibration_paths if not path.is_file()]
        if not missing:
            return
        log.info(f"WAIT calibration_files={len(calibration_paths) - len(missing)}/{len(calibration_paths)}")
        time.sleep(60)


def _load_calibration(path: Path) -> Calibration:
    try:
        return Calibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen calibration artifact: {path}") from error


def main() -> None:
    _wait_for_calibrations()
    spec = get_wbbs_model_spec("nnunet_multihead")
    rows: list[dict[str, object]] = []
    for view, lesion_target in CONFIGURATIONS:
        calibration = _load_calibration(VALIDATION_ROOT / view / lesion_target / "calibration.json")
        run_directory = TEST_ROOT / view / lesion_target
        store = CaseRecordStore(
            run_directory,
            RunMetadata(
                method="lguq",
                split="test",
                model_name=spec.name,
                checkpoint_path=str(spec.checkpoint_path),
                plans_path=str(spec.plans_path),
                raw_dataset=str(RAW_DATASET),
                view=view,
                lesion_target=lesion_target,
                target_name="decoder.block_6",
                connectivity=8,
            ),
        )
        progress = CaseProgressReporter(
            status_path=run_directory / "status.json",
            label=f"lguq:test:{view}:{lesion_target}",
            total_cases=len(load_wbbs_split_cases(RAW_DATASET, "test")),
            completed_cases=len(store.completed_case_ids()),
        )
        log.info(f"START view={view} target={lesion_target} "
            f"completed={len(store.completed_case_ids())}")
        try:
            records = run_wbbs_split(
                spec=spec,
                raw_dataset=RAW_DATASET,
                store=store,
                device="cuda",
                on_case_start=progress.on_case_start,
                on_case_complete=progress.on_case_complete,
            )
            results, summary = evaluate_records(records, calibration)
            write_filtering_records(run_directory / "filtered_records.jsonl", results)
            write_summary(run_directory / "summary.json", summary)
            progress.close(successful=True)
        except BaseException:
            progress.close(successful=False)
            raise
        rows.append(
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
        log.info(f"DONE view={view} target={lesion_target} cases={summary.case_count} "
            f"dice={summary.before.dice:.6f}->{summary.after.dice:.6f} "
            f"fp={summary.false_positive_regions_before}->{summary.false_positive_regions_after}")
    TEST_ROOT.mkdir(parents=True, exist_ok=True)
    with (TEST_ROOT / "performance_before_after.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
