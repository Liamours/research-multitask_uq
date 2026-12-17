"""Fixed LGUQ validation/test matrix for the retrained `a3_dual_decoder_cbam` checkpoint.

Companion to `run_full_lguq_matrix.py`, not an edit to it. That script writes two files at the
`WBBS_FILTERING` root shared across all six original models
(`lguq_full_matrix_status.json`, `lguq_full_matrix_calibration_failures.json`); re-running its
`main()` with the retrained model appended to `MODEL_NAMES` would rewrite both, and per-model reuse
logic being airtight is not something to bet a shared scientific record on. This script duplicates
only `main()`'s loop, scoped to one model, and reuses every other helper unchanged by importing it
from the original module. Everything it writes is under
`WBBS_FILTERING/nnunetcbam_multidecoder/...`, a path that does not exist yet, so nothing here can
collide with the original six models' output.

See `scripts/_retrained_a3_cbam.py` for why this checkpoint is not a tenth registry entry, and
`context/experiments/retraining-and-variance-bridge.md` for the framework-and-hardware confound that
applies to any comparison against the original `a3_dual_decoder_cbam`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# `_retrained_a3_cbam` is imported before anything from `wbbs_lguq`, deliberately. Its patch
# rewrites the `get_wbbs_model_spec`/`default_wbbs_model_specs` attributes on three modules, but a
# `from wbbs_lguq... import get_wbbs_model_spec` executed *before* that patch runs binds a local
# name to the pre-patch function object regardless — module-attribute patching cannot retroactively
# fix a name already bound elsewhere. Importing the patch first, before any such binding exists in
# this file, is what makes every later `from wbbs_lguq... import get_wbbs_model_spec` in this file
# see the patched version.
_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)  # .../scripts, one level above uq/
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_lguq_matrix import (  # noqa: E402
    CONFIGURATIONS, _load_calibration, _raw_dataset, _run_or_reuse, _write_calibration_failure,
    _write_test_table,
)

from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.paths import WBBS_FILTERING  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME
STATUS_PATH = WBBS_FILTERING / f"lguq_full_matrix_status_{MODEL_NAME}.json"
FAILURE_REPORT_PATH = WBBS_FILTERING / f"lguq_full_matrix_calibration_failures_{MODEL_NAME}.json"


class _OverallProgress:
    """Same shape as the original's private `_OverallProgress`, writing to a model-scoped status
    path instead of the hardcoded shared one, so this run never opens the original's status file."""

    def __init__(self, *, completed_cases: int, total_cases: int) -> None:
        self.completed_cases = completed_cases
        self.total_cases = total_cases
        self.reporter = CaseProgressReporter(
            status_path=STATUS_PATH, label=f"lguq:full-matrix:{MODEL_NAME}",
            total_cases=total_cases, completed_cases=completed_cases,
        )

    def on_case_start(self, scope: str, case_id: str) -> None:
        self.reporter.on_case_start(f"{scope}:{case_id}", self.completed_cases, self.total_cases)

    def on_case_complete(self, scope: str, case_id: str) -> None:
        self.completed_cases += 1
        self.reporter.on_case_complete(f"{scope}:{case_id}", self.completed_cases, self.total_cases)

    def close(self, *, successful: bool) -> None:
        self.reporter.close(successful=successful)


def main() -> None:
    from wbbs_lguq.evaluation import load_wbbs_split_cases

    spec = get_wbbs_model_spec(MODEL_NAME)
    raw_dataset = _raw_dataset(spec)
    total_cases = len(CONFIGURATIONS) * sum(
        len(load_wbbs_split_cases(raw_dataset, split)) for split in ("val", "test")
    )
    overall = _OverallProgress(completed_cases=0, total_cases=total_cases)
    calibration_failures: list[dict[str, object]] = []
    try:
        test_rows: list[dict[str, object]] = []
        for view, target in CONFIGURATIONS:
            val_directory = WBBS_FILTERING / spec.name / "lguq" / "val" / view / target
            calibration_path = val_directory / "calibration.json"
            failure_path = val_directory / "calibration_failure.json"
            if failure_path.is_file():
                calibration_failures.append(json.loads(failure_path.read_text(encoding="utf-8")))
                continue
            calibration = _load_calibration(calibration_path) if calibration_path.is_file() else None
            log.info(f"=== {spec.name} / val / {view} / {target} ===")
            try:
                calibration, _ = _run_or_reuse(
                    spec=spec, raw_dataset=raw_dataset, split="val", view=view,
                    lesion_target=target, calibration=calibration, overall_progress=overall,
                )
            except ValueError as error:
                if "no true-positive predicted regions" not in str(error):
                    raise
                calibration_failures.append(
                    _write_calibration_failure(spec=spec, raw_dataset=raw_dataset, view=view,
                                              target=target, error=error)
                )
                continue
            log.info(f"=== {spec.name} / test / {view} / {target} ===")
            _, summary = _run_or_reuse(
                spec=spec, raw_dataset=raw_dataset, split="test", view=view,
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
        FAILURE_REPORT_PATH.write_text(json.dumps(calibration_failures, indent=2), encoding="utf-8")
        overall.close(successful=not calibration_failures)
        log.info(f"\nDone. Calibration failures: {len(calibration_failures)}. "
                f"Test rows written: {len(test_rows)}.")
    except BaseException:
        overall.close(successful=False)
        raise


if __name__ == "__main__":
    main()
