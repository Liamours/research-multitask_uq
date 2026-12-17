"""Run the frozen A2 LGUQ validation calibration, resumably and sequentially."""

from __future__ import annotations


from wbbs_lguq.evaluation import (  # noqa: E402
    CaseRecordStore,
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
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


RAW_DATASET = NNUNET_LESION_BONE_DATASET
OUTPUT_ROOT = WBBS_FILTERING / "nnunet_multihead" / "lguq" / "val"


def main() -> None:
    spec = get_wbbs_model_spec("nnunet_multihead")
    for view in ("anterior", "posterior"):
        for lesion_target in ("any", "benign", "malignant"):
            run_directory = OUTPUT_ROOT / view / lesion_target
            store = CaseRecordStore(
                run_directory,
                RunMetadata(
                    method="lguq",
                    split="val",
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
                label=f"lguq:val:{view}:{lesion_target}",
                total_cases=len(load_wbbs_split_cases(RAW_DATASET, "val")),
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
                calibration = calibrate_from_validation(records)
                results, summary = evaluate_records(records, calibration)
                write_calibration(run_directory / "calibration.json", calibration)
                write_filtering_records(run_directory / "filtered_records.jsonl", results)
                write_summary(run_directory / "summary.json", summary)
                progress.close(successful=True)
            except BaseException:
                progress.close(successful=False)
                raise
            log.info(f"DONE view={view} target={lesion_target} cases={summary.case_count} "
                f"p95={calibration.reference_p95:.6f} "
                f"fp_before={summary.false_positive_regions_before} "
                f"fp_after={summary.false_positive_regions_after}")


if __name__ == "__main__":
    main()
