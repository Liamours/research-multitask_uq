"""Smoke tests: split sizes, the metric against the paper's per-image table, model shapes, a two-epoch run on a few cases.

    uv run pytest

The run needs the GPU and the extracted datasets/ and results/ folders of the project.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bs80k_baselines.data import VIEWS, case_id, load_split, read_gray
from bs80k_baselines.metrics import lesion_bearing_dice, view_rows
from bs80k_baselines.models import build

ROOT = Path(__file__).resolve().parents[4]
BASELINES_CONFIGS = ROOT / "repositories" / "experiments" / "configs" / "baselines"
BASELINES_SRC = ROOT / "repositories" / "experiments" / "code" / "baselines" / "src"
MANIFEST = ROOT / "datasets" / "zenodo_record" / "bs80k_hotspot_and_skeleton_masks" / "manifest.csv"
RECHECK = ROOT / "results" / "analyses" / "inference_recheck-051126" / "nnunetcbam_multidecoder_per_image_dice.csv"
UQ_MASKS = ROOT / "results" / "inferences" / "nnunet" / "nnunetcbam_multidecoder_uq_run" / "test" / "lesion"
LESION = ROOT / "datasets" / "source" / "bs80k" / "labels" / "whole_body-lesion-segmentation" / "otsu_morphology-guarded_smooth"


def test_split_sizes():
    split = load_split(MANIFEST)
    assert {name: len(items) for name, items in split.items()} == {"train": 2340, "validation": 292, "test": 293}


def test_metric_matches_the_paper_table():
    """Dice of the saved MAUF-Net masks of 20 test cases equals the per-image table of the paper's inference recheck."""
    expected = {(row["case"], row["view"], row["target"]): float(row["dice"]) for row in csv.DictReader(RECHECK.open(encoding="utf-8"))}
    split = load_split(MANIFEST)["test"][:20]
    checked = 0
    for patient, study in split:
        case = case_id(patient)
        for view in VIEWS:
            predicted = read_gray(UQ_MASKS / view / f"{case}.png")
            path = LESION / patient / study / f"{view}.png"
            truth = read_gray(path) if path.is_file() else np.zeros_like(predicted)
            for row in view_rows(case, view, predicted, truth):
                assert row["dice"] == pytest.approx(expected[(case, view, row["target"])], abs=1e-9)
                checked += 1
    assert checked == 80


@pytest.mark.parametrize("name", ["bone_segnet"])
def test_forward_and_predict_shapes(name):
    cfg = json.loads((BASELINES_CONFIGS / f"{name}.json").read_text(encoding="utf-8"))
    baseline = build(cfg, ROOT)
    baseline.model.eval()
    side = cfg["data"]["crop"][0]
    logits = baseline.forward(baseline.model, torch.rand(2, 1, side, side), torch.tensor([0, 1]))
    assert logits.shape == (2, 2, side, side)
    assert baseline.class_map(logits).shape == (2, side, side)
    assert baseline.predict(baseline, torch.rand(1, 1, 1024, 256), 0).shape == (1024, 256)


def test_region_matches_on_a_made_up_view():
    from bs80k_baselines.metrics import region_matches

    truth = np.zeros((64, 64), dtype=np.uint8)
    truth[5:10, 5:10] = 2   # lesion 1
    truth[30:35, 30:35] = 2  # lesion 2
    predicted = np.zeros_like(truth)
    predicted[6:9, 6:9] = 2    # matches lesion 1
    predicted[50:55, 50:55] = 2  # false positive
    assert region_matches(predicted, truth) == (1, 1, 2)


def test_fold_table_roles_are_disjoint_and_complete():
    from bs80k_baselines.data import load_fold

    table = ROOT / "datasets" / "folds" / "folds-261114.json"
    for fold in range(5):
        split = load_fold(MANIFEST, table, fold)
        parts = {name: {case_id(p) for p, _ in items} for name, items in split.items()}
        assert len(parts["holdout"]) == 293
        names = list(parts)
        assert all(not parts[a] & parts[b] for i, a in enumerate(names) for b in names[i + 1:])
        assert sum(map(len, parts.values())) == 2924  # 2,925 cases minus the dropped copy of a hold-out image


def test_joint_unet_shapes():
    cfg = json.loads((BASELINES_CONFIGS / "joint_unet.json").read_text(encoding="utf-8"))
    baseline = build(cfg, ROOT)
    baseline.model.eval()
    lesion, bone = baseline.forward(baseline.model, torch.rand(2, 1, 128, 128), None)
    assert lesion.shape == (2, 3, 128, 128) and bone.shape == (2, 13, 128, 128)
    assert baseline.predict(baseline, torch.rand(1, 1, 1024, 256), 0).shape == (1024, 256)
    assert baseline.predict_skeleton(baseline, torch.rand(1, 1, 1024, 256), 0).shape == (1024, 256)
    masks = torch.randint(0, 3, (2, 2, 128, 128))
    masks[:, 1] = torch.randint(0, 13, (2, 128, 128))
    assert baseline.loss(baseline.forward(baseline.model, torch.rand(2, 1, 128, 128), None), masks).item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("name", ["bone_segnet", "joint_unet"])
def test_two_epoch_fold_run_writes_the_table_five_keys(name, tmp_path):
    config = BASELINES_CONFIGS / f"{name}.json"
    done = subprocess.run([sys.executable, "-m", "bs80k_baselines.train", "--config", str(config), "--max-cases", "6", "--epochs", "2",
                           "--fold", "0", "--seed", "7", "--output-dir", str(tmp_path)], cwd=BASELINES_SRC,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    summary = json.loads((tmp_path / "holdout_summary.json").read_text(encoding="utf-8"))
    assert {"malignant_dice", "skeleton_dice", "fp_per_case", "matched", "cases"} <= set(summary)
    assert summary["cases"] == 6 and summary["seed"] == 7 and summary["fold"] == 0
    assert (summary["skeleton_dice"] is not None) == (name == "joint_unet")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
@pytest.mark.parametrize("name", ["bone_segnet"])
def test_two_epoch_run(name, tmp_path):
    config = BASELINES_CONFIGS / f"{name}.json"
    done = subprocess.run([sys.executable, "-m", "bs80k_baselines.train", "--config", str(config), "--max-cases", "6", "--epochs", "2",
                           "--output-dir", str(tmp_path)], cwd=BASELINES_SRC, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert (tmp_path / "best.pt").is_file() and (tmp_path / "last.pt").is_file()
    assert len((tmp_path / "log.csv").read_text(encoding="utf-8").splitlines()) == 3
    summary = json.loads((tmp_path / "test_summary.json").read_text(encoding="utf-8"))
    assert summary["cases"] == 6


def test_extend_completed_cosine_schedule():
    from bs80k_baselines.train import restore_scheduler

    def schedule(epochs):
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=0.001)
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)

    optimizer, pilot = schedule(2)
    expected_optimizer, expected = schedule(100)
    for _ in range(2):
        optimizer.step()
        pilot.step()
        expected_optimizer.step()
        expected.step()
    resumed_optimizer, resumed = schedule(100)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    restore_scheduler(resumed, pilot.state_dict(), 100, 2)
    for _ in range(98):
        assert resumed.get_last_lr() == pytest.approx(expected.get_last_lr())
        resumed_optimizer.step()
        resumed.step()
        expected_optimizer.step()
        expected.step()
    assert resumed.last_epoch == 100
    assert resumed.get_last_lr() == pytest.approx([1e-6])


def test_bone_segnet_protocol_and_sliding_window():
    cfg = json.loads((BASELINES_CONFIGS / "bone_segnet.json").read_text(encoding="utf-8"))
    assert cfg["train"]["val_every"] == 1 and cfg["train"]["patience"] == 30
    assert cfg["model"]["inference"]["mode"] == "full_view"
    sw_cfg = json.loads(json.dumps(cfg))
    sw_cfg["model"]["inference"]["mode"] = "sliding_window"
    baseline = build(sw_cfg, ROOT)
    baseline.model.eval()
    pred = baseline.predict(baseline, torch.rand(1, 1, 320, 256), 0)
    assert pred.shape == (320, 256) and set(np.unique(pred)) <= {0, 1, 2}


def test_joint_unet_manual_skeleton_ignore_flags(tmp_path):
    from PIL import Image
    from bs80k_baselines.data import BONE_IGNORE_INDEX, ViewDataset, manual_views_from_folds
    from bs80k_baselines.models import JointLoss

    folds_csv = ROOT / "datasets" / "folds" / "patient_folds.csv"
    manual = manual_views_from_folds(folds_csv)
    assert ("bs80k_0001", "anterior") in manual and ("bs80k_0001", "posterior") not in manual
    assert ("bs80k_0003", "anterior") not in manual and ("bs80k_0003", "posterior") not in manual

    # Synthetic patient_00001: provide only anterior bone PNG; posterior is ignored and must not be read.
    for sub in ("data/whole_body-raster-raw/patient_00001/study_00001",
                "labels/bone_region-segmentation/pseudo_label-2607/patient_00001/study_00001"):
        (tmp_path / sub).mkdir(parents=True)
    for view in ("anterior", "posterior"):
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(
            tmp_path / "data/whole_body-raster-raw/patient_00001/study_00001" / f"{view}.png")
    Image.fromarray(np.full((16, 16), 3, dtype=np.uint8)).save(
        tmp_path / "labels/bone_region-segmentation/pseudo_label-2607/patient_00001/study_00001/anterior.png")

    ds = ViewDataset(tmp_path, [("patient_00001", "study_00001")], "otsu_morphology-guarded_smooth",
                     crop=None, bone_variant="pseudo_label-2607", manual_bone_views=manual)
    _, ant_masks, _ = ds[0]
    _, post_masks, _ = ds[1]
    assert (ant_masks[1] == 3).all()
    assert (post_masks[1] == BONE_IGNORE_INDEX).all()

    loss_fn = JointLoss()
    lesion_logits = torch.randn((2, 3, 8, 8), requires_grad=True)
    bone_logits = torch.randn((2, 13, 8, 8), requires_grad=True)
    masks = torch.zeros((2, 2, 8, 8), dtype=torch.long)
    masks[:, 1] = BONE_IGNORE_INDEX
    loss = loss_fn((lesion_logits, bone_logits), masks)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.all(bone_logits.grad == 0)
    assert lesion_logits.grad.abs().sum().item() > 0
