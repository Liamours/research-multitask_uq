"""Run settings that the camera-ready cross-validation passes through environment variables.

Every variable is optional. With none set the trainers behave as they did for the earlier single-split runs.

WBBS_SEED               seed for python, numpy and torch, set before the network is built (data-loader workers stay non-deterministic)
WBBS_EPOCHS             number of epochs (default 100)
WBBS_ITERS              training iterations per epoch (default 250, nnU-Net's value)
WBBS_VAL_ITERS          validation iterations per epoch (default 50)
WBBS_WARM_START_FILE    file name of the single-task checkpoint a multi-task CBAM run starts from (default checkpoint_final.pth)
WBBS_WARM_START_PATH    full path of that checkpoint, overrides the folder derived from nnUNet_results and the fold
WBBS_PATIENT_FOLDS      path to datasets/folds/patient_folds.csv; enforces per-view manual skeleton flags (ignore views masked out)
"""
import csv
import os
import random
import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[4])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from paths_bridge import load_paths

SINGLE_TASK_RUN = (
    "Dataset261_BS80KLesionOnly/nnUNetTrainerMultiTask_100epochs__nnUNetPlansA1ControlledBatch4CBAMPostNorm__2d"
)


def env_int(name: str):
    value = os.environ.get(name)
    return int(value) if value else None


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def single_task_checkpoint(fold: int) -> Path:
    """The single-task CBAM checkpoint of the same fold, in the same results root (so the same seed)."""
    explicit = os.environ.get("WBBS_WARM_START_PATH")
    if explicit:
        return Path(explicit)
    from nnunetv2.paths import nnUNet_results

    results_root = (
        Path(nnUNet_results)
        if nnUNet_results
        else load_paths(start=Path(__file__).resolve())["results"] / "weights" / "nnunet"
    )
    fold_dir = results_root / SINGLE_TASK_RUN / f"fold_{fold}"
    requested = os.environ.get("WBBS_WARM_START_FILE")
    if requested:
        return fold_dir / requested
    final_ckpt = fold_dir / "checkpoint_final.pth"
    if not final_ckpt.is_file() and (fold_dir / "checkpoint_best.pth").is_file():
        return fold_dir / "checkpoint_best.pth"
    return final_ckpt


def load_bone_ignore_map(path: str | Path | None = None) -> dict[str, dict[str, bool]] | None:
    """Return {case_id: {'anterior': bool, 'posterior': bool}} where True means ignore the skeleton target."""
    source = path if path is not None else os.environ.get("WBBS_PATIENT_FOLDS")
    if not source:
        return None
    csv_path = Path(source)
    if not csv_path.is_file():
        raise FileNotFoundError(f"WBBS_PATIENT_FOLDS file not found: {csv_path}")
    mapping: dict[str, dict[str, bool]] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            case_id = row["case_id"]
            flags: dict[str, bool] = {}
            for view in ("anterior", "posterior"):
                value = row[f"skeleton_{view}"]
                if value not in ("manual", "ignore"):
                    raise ValueError(f"Unexpected skeleton_{view} flag for {case_id}: {value!r}")
                flags[view] = value == "ignore"
            mapping[case_id] = flags
    return mapping
