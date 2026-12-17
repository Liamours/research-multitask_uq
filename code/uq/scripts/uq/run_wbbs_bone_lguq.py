"""Run resumable class-wise LGUQ filtering for WBBS bone checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.evaluation.wbbs_bone_filtering import (  # noqa: E402
    BONE_LABELS,
    BoneRunMetadata,
    calibrate_bone_label,
    evaluate_bone_lguq_split,
    run_wbbs_bone_split,
    write_bone_segmentation_csv,
    write_bone_segmentation_summary,
)
from wbbs_lguq.evaluation.wbbs_filtering import (  # noqa: E402
    Calibration,
    CaseRecordStore,
    evaluate_records,
    load_wbbs_split_cases,
    write_calibration,
    write_filtering_records,
    write_summary,
)
from wbbs_lguq.integrations import get_wbbs_model_spec, load_wbbs_nnunet_model  # noqa: E402
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING


RAW_DATASET = NNUNET_LESION_BONE_DATASET
BONE_MODEL_NAMES = (
    "nnunet_multihead",
    "nnunetcbam_multihead",
    "nnunet_multidecoder",
    "a3_dual_decoder_cbam",
)


class _OverallProgress:
    """Aggregate the many label-specific loops into one honest global ETA."""

    def __init__(self, *, status_path: Path, completed_cases: int, total_cases: int) -> None:
        self.completed_cases = completed_cases
        self.total_cases = total_cases
        self.reporter = CaseProgressReporter(
            status_path=status_path,
            label="bone-lguq:all-models",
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


def _saved_case_count(root: Path) -> int:
    """Count valid persisted records so a resumed global bar starts correctly."""
    completed = 0
    for split in ("val", "test"):
        for view in ("anterior", "posterior"):
            for bone_label in BONE_LABELS:
                path = root / split / view / f"label_{bone_label}" / "records.jsonl"
                if not path.exists():
                    continue
                case_ids: set[str] = set()
                for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        case_id = json.loads(line)["case_id"]
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                        raise RuntimeError(f"Invalid saved record: {path}:{line_number}") from error
                    if not isinstance(case_id, str) or not case_id or case_id in case_ids:
                        raise RuntimeError(f"Invalid or duplicate case ID in saved records: {path}:{line_number}")
                    case_ids.add(case_id)
                completed += len(case_ids)
    return completed


def _target_name(topology: str) -> str:
    return "bone_decoder.block_6" if topology == "dual_decoder" else "decoder.block_6"


def _load_calibration(path: Path) -> Calibration:
    try:
        return Calibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen bone LGUQ calibration: {path}") from error


def _calibration_failure_path(root: Path, view: str, bone_label: int) -> Path:
    return root / "val" / view / f"label_{bone_label}" / "calibration_failure.json"


def _write_bone_calibration_failure(
    *, spec, root: Path, view: str, bone_label: int, target_name: str,
    completed_validation_cases: int, error: ValueError,
) -> dict[str, object]:
    """Persist an explicit protocol failure; never derive calibration from test data.

    Mirrors run_full_lguq_matrix.py's `_write_calibration_failure` for the lesion path: some bone
    labels are rare or absent enough in a view that validation never yields a true-positive predicted
    region to calibrate LGUQ's P95 threshold against. That is a real property of the model and split,
    not a bug, so it is recorded rather than silently worked around, and test is never scored for a
    label whose calibration never existed.
    """
    payload = {
        "state": "calibration_failed",
        "reason": str(error),
        "model": spec.name,
        "split": "val",
        "view": view,
        "bone_label": bone_label,
        "target_name": target_name,
        "completed_validation_cases": completed_validation_cases,
        "policy": "No test filtering or test-label-derived calibration was performed.",
    }
    failure_path = _calibration_failure_path(root, view, bone_label)
    failure_path.parent.mkdir(parents=True, exist_ok=True)
    failure_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    test_directory = root / "test" / view / f"label_{bone_label}"
    test_directory.mkdir(parents=True, exist_ok=True)
    (test_directory / "blocked_by_calibration_failure.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def _run_label(
    *,
    model,
    spec,
    root: Path,
    split: str,
    view: str,
    bone_label: int,
    device: str,
    overall_progress: _OverallProgress,
):
    target_name = _target_name(spec.topology)
    run_directory = root / split / view / f"label_{bone_label}"

    if split != "val" and _calibration_failure_path(root, view, bone_label).is_file():
        # Validation already recorded that this label cannot be calibrated; per policy, test is
        # never scored for it either, so this returns without touching the model or the GPU.
        return None

    metadata = BoneRunMetadata(
        method="lguq",
        split=split,
        model_name=spec.name,
        checkpoint_path=str(spec.checkpoint_path),
        plans_path=str(spec.plans_path),
        raw_dataset=str(RAW_DATASET),
        view=view,
        bone_label=bone_label,
        target_name=target_name,
    )
    store = CaseRecordStore(run_directory, metadata)
    progress = CaseProgressReporter(
        status_path=run_directory / "status.json",
        label=f"bone-lguq:{spec.name}:{split}:{view}:label_{bone_label}",
        total_cases=len(load_wbbs_split_cases(RAW_DATASET, split)),
        completed_cases=len(store.completed_case_ids()),
    )
    try:
        scope = f"{spec.name}:{split}:{view}:label_{bone_label}"

        def on_case_start(case_id: str, completed_cases: int, total_cases: int) -> None:
            progress.on_case_start(case_id, completed_cases, total_cases)
            overall_progress.on_case_start(scope, case_id)

        def on_case_complete(case_id: str, completed_cases: int, total_cases: int) -> None:
            progress.on_case_complete(case_id, completed_cases, total_cases)
            overall_progress.on_case_complete(scope, case_id)

        records = run_wbbs_bone_split(
            spec=spec,
            raw_dataset=RAW_DATASET,
            store=store,
            model=model,
            device=device,
            on_case_start=on_case_start,
            on_case_complete=on_case_complete,
        )
        if split == "val":
            try:
                calibration = calibrate_bone_label(records)
            except ValueError as error:
                if "no true-positive predicted regions" not in str(error):
                    raise
                progress.close(successful=False)
                _write_bone_calibration_failure(
                    spec=spec, root=root, view=view, bone_label=bone_label, target_name=target_name,
                    completed_validation_cases=len(records), error=error,
                )
                return None
            write_calibration(run_directory / "calibration.json", calibration)
        else:
            calibration = _load_calibration(root / "val" / view / f"label_{bone_label}" / "calibration.json")
        results, summary = evaluate_records(records, calibration)
        write_filtering_records(run_directory / "filtered_records.jsonl", results)
        write_summary(run_directory / "summary.json", summary)
        progress.close(successful=True)
        return {result.record.case_id: result for result in results}
    except BaseException:
        progress.close(successful=False)
        raise


def _run_split(
    *, model, spec, root: Path, split: str, device: str, overall_progress: _OverallProgress
) -> list[dict[str, object]]:
    """Run every bone label for both views; return any calibration failures hit along the way."""
    calibration_failures: list[dict[str, object]] = []
    for view in ("anterior", "posterior"):
        filtering_by_label = {
            label: _run_label(
                model=model,
                spec=spec,
                root=root,
                split=split,
                view=view,
                bone_label=label,
                device=device,
                overall_progress=overall_progress,
            )
            for label in BONE_LABELS
        }
        missing_labels = [label for label, result in filtering_by_label.items() if result is None]
        metrics_directory = root / "metrics"
        metrics_directory.mkdir(parents=True, exist_ok=True)
        if missing_labels:
            # evaluate_bone_lguq_split needs a filtering decision for every one of the 12 labels to
            # reassemble the 13-class bone map; a missing label means that map cannot be built for
            # this split/view, so this records the gap explicitly rather than reassembling with one.
            payload = {
                "state": "blocked_by_calibration_failure",
                "model": spec.name,
                "split": split,
                "view": view,
                "missing_bone_labels": missing_labels,
                "policy": "Reassembled multi-class bone Dice needs a filtering decision for every "
                          "label; skipped for this split/view instead of reassembled with a gap.",
            }
            calibration_failures.append(payload)
            (metrics_directory / f"{split}_{view}_blocked_by_calibration_failure.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            continue
        summary = evaluate_bone_lguq_split(
            spec=spec,
            raw_dataset=RAW_DATASET,
            split=split,
            view=view,
            filtering_by_label=filtering_by_label,
            device=device,
        )
        write_bone_segmentation_summary(metrics_directory / f"{split}_{view}_before_after.json", summary)
        write_bone_segmentation_csv(metrics_directory / f"{split}_{view}_before_after.csv", summary)
    return calibration_failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=BONE_MODEL_NAMES)
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.all_models and args.model is not None:
        parser.error("Choose either --model or --all-models, not both.")
    model_names = BONE_MODEL_NAMES if args.all_models else (args.model or "nnunet_multihead",)
    cases_per_split = sum(len(load_wbbs_split_cases(RAW_DATASET, split)) for split in ("val", "test"))
    total_cases = len(model_names) * len(BONE_LABELS) * 2 * cases_per_split
    roots = [WBBS_FILTERING / name / "bone_lguq" for name in model_names]
    completed_cases = sum(_saved_case_count(root) for root in roots)
    overall_progress = _OverallProgress(
        status_path=WBBS_FILTERING / "bone_lguq_all_models_status.json",
        completed_cases=completed_cases,
        total_cases=total_cases,
    )
    calibration_failures: list[dict[str, object]] = []
    try:
        for model_name, root in zip(model_names, roots):
            spec = get_wbbs_model_spec(model_name)
            if spec.topology == "single_decoder":
                raise ValueError(f"{spec.name} is lesion-only; choose an A2 or A3 bone-capable model.")
            model = load_wbbs_nnunet_model(spec, device=args.device)
            try:
                calibration_failures += _run_split(
                    model=model,
                    spec=spec,
                    root=root,
                    split="val",
                    device=args.device,
                    overall_progress=overall_progress,
                )
                calibration_failures += _run_split(
                    model=model,
                    spec=spec,
                    root=root,
                    split="test",
                    device=args.device,
                    overall_progress=overall_progress,
                )
            finally:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if calibration_failures:
            (WBBS_FILTERING / "bone_lguq_all_models_calibration_failures.json").write_text(
                json.dumps(calibration_failures, indent=2), encoding="utf-8"
            )
        overall_progress.close(successful=not calibration_failures)
    except BaseException:
        overall_progress.close(successful=False)
        raise


if __name__ == "__main__":
    main()
