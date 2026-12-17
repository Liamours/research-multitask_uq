"""Class-wise bone LGUQ filtering for the retrained `a3_dual_decoder_cbam` checkpoint.

Companion to `run_wbbs_bone_lguq.py`, not an edit to it. That script's `--model` flag is validated
against a hardcoded `BONE_MODEL_NAMES` tuple via `argparse choices`, so it cannot accept an
unregistered name without editing the file. It also writes one shared status file at the
`WBBS_FILTERING` root (`bone_lguq_all_models_status.json`) that this script must not touch. Reuses
`_run_split`, `_OverallProgress`, and `_saved_case_count` unchanged; only the model, the status
filename, and the output root (already per-model: `WBBS_FILTERING/<name>/bone_lguq/`) differ.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Import order matters: see run_full_lguq_matrix_nnunetcbam_multidecoder_retrain.py's comment on why the registry
# patch must be imported before any `from wbbs_lguq... import get_wbbs_model_spec`-style binding.
_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_wbbs_bone_lguq import (  # noqa: E402
    BONE_LABELS, RAW_DATASET, _OverallProgress, _run_split, _saved_case_count,
)

import torch  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import load_wbbs_split_cases  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec, load_wbbs_nnunet_model  # noqa: E402
from wbbs_lguq.paths import WBBS_FILTERING  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    spec = get_wbbs_model_spec(MODEL_NAME)
    if spec.topology == "single_decoder":
        raise ValueError(f"{spec.name} is lesion-only; not applicable here.")

    root = WBBS_FILTERING / spec.name / "bone_lguq"
    cases_per_split = sum(len(load_wbbs_split_cases(RAW_DATASET, split)) for split in ("val", "test"))
    total_cases = len(BONE_LABELS) * 2 * cases_per_split
    completed_cases = _saved_case_count(root)
    overall_progress = _OverallProgress(
        status_path=WBBS_FILTERING / f"bone_lguq_status_{MODEL_NAME}.json",
        completed_cases=completed_cases, total_cases=total_cases,
    )
    model = load_wbbs_nnunet_model(spec, device=DEVICE)
    calibration_failures: list[dict[str, object]] = []
    try:
        log.info(f"=== {spec.name} / val ===")
        calibration_failures += _run_split(model=model, spec=spec, root=root, split="val", device=DEVICE,
                  overall_progress=overall_progress)
        log.info(f"=== {spec.name} / test ===")
        calibration_failures += _run_split(model=model, spec=spec, root=root, split="test", device=DEVICE,
                  overall_progress=overall_progress)
        if calibration_failures:
            failure_report = WBBS_FILTERING / f"bone_lguq_calibration_failures_{MODEL_NAME}.json"
            failure_report.write_text(json.dumps(calibration_failures, indent=2), encoding="utf-8")
            log.info(f"{len(calibration_failures)} calibration failure(s), see {failure_report}")
        overall_progress.close(successful=not calibration_failures)
        log.info(f"\nDone. Output under {root}")
    except BaseException:
        overall_progress.close(successful=False)
        raise
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
