"""Unit tests for the shared PATHS.yaml bridge (Python modules and Bash runner)."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[2]
CODE_DIR = EXPERIMENTS / "code"
SCRIPTS_DIR = EXPERIMENTS / "scripts"
for directory in (CODE_DIR, SCRIPTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import common as supplement_common  # noqa: E402
from paths_bridge import load_paths, resolve_path  # noqa: E402

_UQ_PATHS_SPEC = importlib.util.spec_from_file_location("wbbs_lguq_paths", CODE_DIR / "uq" / "src" / "wbbs_lguq" / "paths.py")
uq_paths = importlib.util.module_from_spec(_UQ_PATHS_SPEC)
_UQ_PATHS_SPEC.loader.exec_module(uq_paths)

PROJECT_ROOT = EXPERIMENTS.parents[1]
BASH_BRIDGE = PROJECT_ROOT / "repositories" / "general" / "scripts" / "dataset_paths.sh"


def test_load_paths_and_resolve_workspace():
    resolved = load_paths(start=CODE_DIR)
    assert resolved["root"] == PROJECT_ROOT
    assert resolved["datasets"] == PROJECT_ROOT / "datasets"
    assert resolved["results"] == PROJECT_ROOT / "results"
    assert resolved["repositories"] == PROJECT_ROOT / "repositories"
    assert resolve_path("datasets/folds/split_plan.json", resolved) == PROJECT_ROOT / "datasets/folds/split_plan.json"
    assert resolve_path("results/weights/nnunet", resolved) == PROJECT_ROOT / "results/weights/nnunet"


def test_custom_paths_yml_redirects_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ext_data = tmp_path / "external_datasets"
    ext_results = tmp_path / "external_results"
    bridge = tmp_path / "PATHS.yml"
    bridge.write_text(
        "\n".join([
            "# custom bridge",
            f"datasets: {ext_data}",
            f"results: {ext_results}",
            "literatures: literatures",
            "manuscripts: manuscripts",
            "repositories: repositories",
            "wiki: wiki",
            "logs: custom_logs",
            "archive: archive",
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WBBS_PATHS_FILE", str(bridge))
    resolved = load_paths()
    assert resolved["root"] == tmp_path.resolve()
    assert resolved["datasets"] == ext_data.resolve()
    assert resolved["results"] == ext_results.resolve()
    assert resolved["logs"] == (tmp_path / "custom_logs").resolve()
    assert resolve_path("datasets/folds/patient_folds.csv", resolved) == ext_data.resolve() / "folds/patient_folds.csv"
    assert resolve_path("results/cv_runs/job", resolved) == ext_results.resolve() / "cv_runs/job"


def test_paths_bridge_error_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WBBS_PATHS_FILE", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        load_paths()

    bad_syntax = tmp_path / "bad.yaml"
    bad_syntax.write_text("not_a_key_value_line\n", encoding="utf-8")
    monkeypatch.setenv("WBBS_PATHS_FILE", str(bad_syntax))
    with pytest.raises(ValueError):
        load_paths()

    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("datasets: datasets\n", encoding="utf-8")
    monkeypatch.setenv("WBBS_PATHS_FILE", str(incomplete))
    with pytest.raises(KeyError):
        load_paths()


def test_wbbs_lguq_paths_and_supplement_common():
    assert uq_paths.WORKSPACE == PROJECT_ROOT
    assert uq_paths.PACKAGE_ROOT == CODE_DIR / "uq"
    assert uq_paths.NNUNET_REPO == CODE_DIR / "nnunetv2_multitask"
    assert uq_paths.SEGFORMER_REPO == CODE_DIR / "segformer_multitask"
    assert uq_paths.DATASET_ROOT == PROJECT_ROOT / "datasets/source"
    assert uq_paths.WEIGHTS == PROJECT_ROOT / "results/weights"
    assert uq_paths.LOGS == PROJECT_ROOT / "logs"

    assert supplement_common.default_project() == PROJECT_ROOT
    assert supplement_common.project_path(PROJECT_ROOT, "results/weights/nnunet") == PROJECT_ROOT / "results/weights/nnunet"


def test_bash_dataset_paths_bridge(tmp_path: Path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("WBBS_")}
    res = subprocess.run(
        ["bash", "-c", f'. "{BASH_BRIDGE}" && printf "%s|%s|%s|%s|%s" "$WORKSPACE" "$DATASET_ROOT" "$WEIGHTS_ROOT" "$REPOSITORIES" "$LOGS_ROOT"'],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert res.stdout == "|".join([
        str(PROJECT_ROOT),
        str(PROJECT_ROOT / "datasets/source"),
        str(PROJECT_ROOT / "results/weights"),
        str(PROJECT_ROOT / "repositories"),
        str(PROJECT_ROOT / "logs"),
    ])

    bad = tmp_path / "incomplete.yaml"
    bad.write_text("datasets: datasets\n", encoding="utf-8")
    env["WBBS_PATHS_FILE"] = str(bad)
    failed = subprocess.run(
        ["bash", "-c", f'. "{BASH_BRIDGE}"'],
        capture_output=True,
        text=True,
        env=env,
    )
    assert failed.returncode != 0
    assert "Missing required key" in failed.stderr


def test_single_task_checkpoint_paths_and_best_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    nnunet_root = CODE_DIR / "nnunetv2_multitask"
    if str(nnunet_root) not in sys.path:
        sys.path.insert(0, str(nnunet_root))
    import nnunetv2.paths as nn_paths
    from nnunetv2.training.nnUNetTrainer.cv_settings import SINGLE_TASK_RUN, single_task_checkpoint

    monkeypatch.delenv("WBBS_WARM_START_PATH", raising=False)
    monkeypatch.delenv("WBBS_WARM_START_FILE", raising=False)
    monkeypatch.setattr(nn_paths, "nnUNet_results", None)
    assert single_task_checkpoint(0) == PROJECT_ROOT / "results/weights/nnunet" / SINGLE_TASK_RUN / "fold_0/checkpoint_final.pth"

    fold_dir = tmp_path / SINGLE_TASK_RUN / "fold_0"
    fold_dir.mkdir(parents=True)
    best_ckpt = fold_dir / "checkpoint_best.pth"
    best_ckpt.write_bytes(b"stub")
    monkeypatch.setattr(nn_paths, "nnUNet_results", str(tmp_path))
    assert single_task_checkpoint(0) == best_ckpt

