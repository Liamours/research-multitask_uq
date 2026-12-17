"""Shared helpers of the camera-ready cross-validation scripts: spec, paths, run names, environment."""
import json
import os
import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from paths_bridge import load_paths, resolve_path  # noqa: E402

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]
SPEC = Path(__file__).resolve().parents[2] / "configs" / "camera_ready.json"


def load_spec(tag: str = "", path: Path = SPEC) -> dict:
    """The spec; a tag (the smoke tests use "smoke") moves every output root to a sibling folder with that suffix."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    if tag:
        for key in ("results_root", "run_root", "baselines_root"):
            spec["paths"][key] += f"_{tag}"
    return spec


def path_of(spec: dict, key: str, seed: int | None = None) -> Path:
    value = spec["paths"][key]
    formatted = value.format(seed=seed) if "{seed}" in value else value
    return resolve_path(formatted, PATHS)


def run_id(model: str, fold: int, seed: int) -> str:
    """Words of one group joined by an underscore, sections by a hyphen."""
    return f"{model}-fold_{fold}-seed_{seed}"


def trainer_dir_name(spec: dict, model_spec: dict) -> str:
    return f"{model_spec['trainer']}__{model_spec['plans']}__{spec['data']['nnunet_configuration']}"


def model_dir(spec: dict, model: str, seed: int) -> Path:
    m = spec["models"][model]
    return path_of(spec, "results_root", seed) / m["dataset_name"] / trainer_dir_name(spec, m)


def final_checkpoint(spec: dict, model: str, fold: int, seed: int) -> Path:
    return model_dir(spec, model, seed) / f"fold_{fold}" / "checkpoint_final.pth"


def nnunet_environment(spec: dict, seed: int) -> dict:
    """Environment of a nnU-Net process: data roots, the results root of this seed and the fork on the path."""
    env = dict(os.environ)
    env["nnUNet_raw"] = str(path_of(spec, "nnunet_raw"))
    env["nnUNet_preprocessed"] = str(path_of(spec, "nnunet_preprocessed"))
    env["nnUNet_results"] = str(path_of(spec, "results_root", seed))
    extra = [str(path_of(spec, "nnunet_repo")), str(path_of(spec, "uq_src"))]
    env["PYTHONPATH"] = os.pathsep.join(extra + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    # The archived Windows runs used uncompiled state dicts. Keep those keys on Linux.
    env["nnUNet_compile"] = "false"
    env.pop("WBBS_WARM_START_PATH", None)
    env["WBBS_SEED"] = str(seed)
    if "patient_folds" in spec["paths"]:
        env["WBBS_PATIENT_FOLDS"] = str(path_of(spec, "patient_folds"))
    return env


def use_fork_on_path(spec: dict) -> None:
    for key in ("nnunet_repo", "uq_src", "draft_scripts"):
        text = str(path_of(spec, key))
        if text not in sys.path:
            sys.path.insert(0, text)


def load_split_plan(spec: dict) -> dict:
    """Return the audited seven-setting split plan (five folds at seed 42; three seeds on fold 0)."""
    return json.loads(path_of(spec, "split_plan").read_text(encoding="utf-8"))


def validate_folds(spec: dict) -> dict:
    """Check the frozen patient assignment before writing splits or scheduling any model."""
    table = json.loads(path_of(spec, "fold_table").read_text(encoding="utf-8"))
    rules = spec["folds"]
    holdout = set(table["holdout"])
    excluded = set(rules["excluded_cases"])
    if (len(table["folds"]) != rules["n_folds"] or len(holdout) != rules["holdout_size"]
            or len(holdout) != len(table["holdout"]) or excluded & holdout
            or set(table["dropped_copies_of_holdout"]) != excluded):
        raise ValueError("Unexpected fold count, hold-out or excluded cases")
    tests = [case for fold in table["folds"] for case in fold["test"]]
    pool = set(tests)
    if len(pool) != len(tests) or pool & (holdout | excluded) or len(pool | holdout | excluded) != spec["data"]["cases"]:
        raise ValueError("Test folds must partition the development patients exactly once")
    for index, fold in enumerate(table["folds"]):
        parts = [fold[key] for key in ("train", "val", "test")]
        if set().union(*parts) != pool or sum(map(len, parts)) != len(pool) or not all(parts):
            raise ValueError(f"Overlap or missing patients in fold {index}")
        for a, b in rules["duplicate_pairs"]:
            if not any(a in part and b in part for part in parts):
                raise ValueError(f"Duplicate patients split in fold {index}: {a}, {b}")
    return table
