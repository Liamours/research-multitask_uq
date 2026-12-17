"""Whole-view evaluation of a baseline on the cases of one split, with the lesion-bearing Dice of the paper.

    uv run python -m bs80k_baselines.evaluate --config configs/bone_segnet.json --split test

Writes <output_dir>/<split>_per_image_dice.csv (columns of the per-image tables of the paper) and <split>_summary.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[3])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from paths_bridge import load_paths, resolve_path

import torch
from tqdm import tqdm

from .data import VIEWS, case_id, load_split, read_bone, read_view
from .metrics import lesion_bearing_dice, view_rows
from .models import build

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]


def evaluate_items(baseline, dataset_root: Path, items, lesion_variant: str, device, amp: bool = True, desc: str = "views") -> list[dict]:
    baseline.model.eval()
    rows = []
    for patient, study in tqdm(items, desc=desc, unit="case", leave=False):
        for view in VIEWS:
            image, mask = read_view(dataset_root, patient, study, view, lesion_variant)
            tensor = torch.from_numpy(image.astype("float32") / 255.0)[None, None].to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                predicted = baseline.predict(baseline, tensor, VIEWS.index(view))
            rows.extend(view_rows(case_id(patient), view, predicted, mask))
    return rows


def skeleton_rows(baseline, dataset_root: Path, items, bone_variant: str, manual: set, device, amp: bool, regions: int) -> list[dict]:
    """Skeleton Dice of a joint model on the views with a manual skeleton label: mean over the regions present in the label."""
    import numpy as np

    baseline.model.eval()
    rows = []
    for patient, study in items:
        for view in VIEWS:
            if (case_id(patient), view) not in manual:
                continue
            image, _ = read_view(dataset_root, patient, study, view, "")
            truth = read_bone(dataset_root, patient, study, view, bone_variant)
            tensor = torch.from_numpy(image.astype("float32") / 255.0)[None, None].to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                predicted = baseline.predict_skeleton(baseline, tensor, VIEWS.index(view))
            values = [2 * np.logical_and(predicted == label, truth == label).sum() / ((predicted == label).sum() + (truth == label).sum())
                      for label in range(1, regions + 1) if (truth == label).any()]
            rows.append({"case": case_id(patient), "view": view, "skeleton_dice": float(np.mean(values))})
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    paths = {key: resolve_path(value, PATHS) for key, value in cfg["paths"].items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = build(cfg, PATHS["repositories"])
    state = torch.load(paths["output_dir"] / f"{args.checkpoint}.pt", map_location=device, weights_only=True)
    baseline.model.load_state_dict(state["model"] if "model" in state else state)
    baseline.model.to(device)
    items = load_split(paths["manifest"])[args.split][: args.max_cases]
    rows = evaluate_items(baseline, paths["dataset_root"], items, cfg["lesion_variant"], device, cfg["train"]["amp"], f"{args.split}")
    write_rows(paths["output_dir"] / f"{args.split}_per_image_dice.csv", rows)
    summary = lesion_bearing_dice(rows)
    (paths["output_dir"] / f"{args.split}_summary.json").write_text(json.dumps({"cases": len(items), "dice": summary}, indent=2), encoding="utf-8")
    print(args.split, len(items), "cases", {key: round(value, 4) for key, value in summary.items()})


if __name__ == "__main__":
    main()
