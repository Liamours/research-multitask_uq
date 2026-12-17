"""Check the SOTA queue and comparison table without training."""
import csv
import json
import sys
from pathlib import Path

import pytest

REPOS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOS / "experiments/code/cv_runs"))
sys.path.insert(0, str(REPOS / "draft_writing/scripts"))
import build_table_compare as compare
import run_queue

MODELS = ["bone_segnet", "joint_unet"]


@pytest.mark.parametrize("args", [[], ["--all"], ["--smoke"]])
def test_only_sota_is_active(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["run_queue.py", "--dry-run", *args])
    calls = []
    monkeypatch.setattr(run_queue, "execute", lambda spec, jobs, smoke, dry: calls.append(jobs))
    run_queue.main()
    assert calls == [[(model, 0, 42) for model in MODELS]]


@pytest.mark.parametrize("args", [["--models", "swin_unet"], ["--models", "mauf_net"], ["--models", "cbam_continue"],
                                  ["--seed", "43"], ["--fold", "1"]])
def test_paused_jobs_cannot_be_launched(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["run_queue.py", "--dry-run", *args])
    with pytest.raises(SystemExit) as error:
        run_queue.main()
    assert error.value.code == 2


def test_sota_only_table(tmp_path, monkeypatch):
    config = REPOS / "draft_writing/configs/table_sota.json"
    monkeypatch.setattr(compare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_table_compare.py", "--config", str(config)])
    for model in MODELS:
        directory = tmp_path / "results/baselines" / model / "fold_0-seed_42"
        directory.mkdir(parents=True)
        data = dict(malignant_dice=0.41, skeleton_dice=0.78 if model == "joint_unet" else None,
                    fp_per_case=1.5, matched=0.53, cases=293, fold=0, seed=42)
        (directory / "holdout_summary.json").write_text(json.dumps(data))
    compare.main()
    with (tmp_path / "manuscripts/components/tables/table_sota.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model"] for row in rows] == ["Bone-Segnet", "Joint U-Net"]
    assert [row["skeleton_dice"] for row in rows] == ["", "0.7800"]
