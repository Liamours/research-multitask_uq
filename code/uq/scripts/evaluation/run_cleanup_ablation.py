"""Post-hoc cleanup ablation for nnU-Net models: does removing small predicted lesion components
help? SegFormer needs an extra relay-regeneration step first (its saved predictions aren't in this
evaluator's <task>/<view>/<case_id>.png layout yet) - deliberately out of scope here, a follow-up
once this nnU-Net version is confirmed correct.

inferences/nnunet/<model>/test/{lesion,bone}/<view>/<case_id>.png (existing predictions)
  + uncertainty_quantification/<model>/methods/val/<view>/<benign,malignant>/records.jsonl
  -> fit per-view-per-class min_pixels (smallest validation true-positive region area, so cleanup
     never discards a validation true positive), clean lesion masks; bone predictions hardlinked
     through unchanged (evaluate_multitask_prediction_folder needs both tasks present)
  -> inferences/nnunet/<model>_cleaned/test/{lesion,bone}/<view>/<case_id>.png
  -> nnUNetv2_evaluate_multitask (subprocess, uv run, this project's own existing evaluator - no
     metric code reimplemented here) -> metrics/<model>_cleaned/test_metrics.json

Also re-evaluates the untouched baseline predictions into metrics/<model>_baseline_recheck/, a
double-check that the existing metrics/<model>/test_metrics.json is still reproducible from the
current on-disk prediction PNGs before trusting a before/after comparison built on top of it
(skip with --skip-baseline-recheck once that has been confirmed once for a given model).

No GPU, no model load: post-processes already-saved prediction PNGs against already-saved
validation UQ records, plus one CPU-only evaluator subprocess call per folder. Run from the
nnunetv2_multitask venv (the evaluator needs scipy, only installed there):
    cd repositories/nnunetv2_multitask && uv run python ../segmentation_uncertainty_quantification/scripts/evaluation/run_cleanup_ablation.py --model nnunet_late
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq import runlog
from wbbs_lguq.paths import INFERENCES, METRICS, NNUNET_LESION_BONE_DATASET, NNUNET_REPO
from wbbs_lguq.postprocess.cleanup import clean_lesion_prediction_folder
from wbbs_lguq.viz.records import fit_min_pixels_threshold

log = runlog.configure(__file__)

LESION_LABELS = {"benign": 1, "malignant": 2}
VIEWS = ("anterior", "posterior")


def _fit_thresholds(model: str) -> dict[tuple[str, int], int]:
    thresholds: dict[tuple[str, int], int] = {}
    for view in VIEWS:
        for class_name, label_value in LESION_LABELS.items():
            threshold = fit_min_pixels_threshold(model, view, class_name)
            if threshold is None:
                log.info(f"  {view}/{class_name}: no fitted threshold (too few validation true "
                         "positives) - left untouched")
                continue
            log.info(f"  {view}/{class_name}: min_pixels={threshold}")
            thresholds[(view, label_value)] = threshold
    return thresholds


def _hardlink_folder(source_dir: Path, destination_dir: Path) -> int:
    linked = 0
    for view_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
        destination_view_dir = destination_dir / view_dir.name
        destination_view_dir.mkdir(parents=True, exist_ok=True)
        for source_file in sorted(view_dir.glob("*.png")):
            destination_file = destination_view_dir / source_file.name
            if destination_file.exists():
                destination_file.unlink()
            destination_file.hardlink_to(source_file)
            linked += 1
    return linked


def _evaluate(predictions: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "run", "nnUNetv2_evaluate_multitask",
         "--raw_dataset", str(NNUNET_LESION_BONE_DATASET),
         "--predictions", str(predictions),
         "--split", "test",
         "--output", str(output)],
        cwd=NNUNET_REPO, check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Registry name, e.g. nnunet_late.")
    parser.add_argument("--skip-baseline-recheck", action="store_true",
                        help="Skip re-evaluating the untouched baseline predictions.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    source = INFERENCES / "nnunet" / args.model / "test"
    destination = INFERENCES / "nnunet" / f"{args.model}_cleaned" / "test"
    if not source.is_dir():
        raise SystemExit(f"No baseline predictions at {source}")

    log.info(f"fitting min_pixels thresholds for {args.model} from validation records")
    thresholds = _fit_thresholds(args.model)

    if destination.exists():
        shutil.rmtree(destination)
    bone_linked = _hardlink_folder(source / "bone", destination / "bone")
    log.info(f"hardlinked {bone_linked} unchanged bone predictions -> {destination / 'bone'}")
    lesion_written = clean_lesion_prediction_folder(source / "lesion", destination / "lesion", thresholds)
    log.info(f"cleaned {lesion_written} lesion prediction files -> {destination / 'lesion'}")

    if not args.skip_baseline_recheck:
        recheck_output = METRICS / f"{args.model}_baseline_recheck" / "test_metrics.json"
        log.info(f"re-evaluating untouched baseline predictions -> {recheck_output}")
        _evaluate(source, recheck_output)

    cleaned_output = METRICS / f"{args.model}_cleaned" / "test_metrics.json"
    log.info(f"evaluating cleaned predictions -> {cleaned_output}")
    _evaluate(destination, cleaned_output)

    log.info(f"done: {cleaned_output}")


if __name__ == "__main__":
    main()
