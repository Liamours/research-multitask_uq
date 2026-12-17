"""Protocol checks for the three single runs, independent of torch and the Colab inputs."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "cv_runs"))
from mauf_ablation import ARMS, MANIFEST, SEED, original_split, settings


def test_original_ids():
    train, val, test = map(set, original_split(MANIFEST))
    assert (len(train), len(val), len(test)) == (2340, 292, 293)
    assert not train & val and not train & test and not val & test
    assert "bs80k_3216" in train and "bs80k_0831" in test
    root = Path(__file__).resolve().parents[4]
    ref_csv = root / "results/baselines/mauf_split-100epochs-261212/bone_segnet/test_per_image_dice.csv"
    if ref_csv.is_file():
        with ref_csv.open() as stream:
            assert test == {r["case"] for r in csv.DictReader(stream)}


def test_only_patch_and_loss_change():
    assert SEED == 42 and set(ARMS) == {"A", "B", "C"}
    orig, alternative = settings("B")
    assert alternative and orig["configurations"]["2d"]["patch_size"] == [896, 256]
    for arm in ("A", "C"):
        plan, alternative = settings(arm)
        assert alternative == (arm == "C")
        assert plan["configurations"]["2d"]["patch_size"] == [256, 256]
        plan["configurations"]["2d"]["patch_size"] = [896, 256]
        assert plan == orig
