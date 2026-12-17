"""Task 4 (Q1): does the ground-truth malignant-region concentration pattern show up in the
model's own predictions, and is it the same for cases the model trained on (train/val) versus
held-out cases (test)? nnunet_multihead, both views, all 2925 cases, predicted lesion class vs
ground-truth bone region labels.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image


from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair
from wbbs_lguq.paths import ANALYSES, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = ANALYSES / "nnunetv2"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
VIEWS = {"anterior": "_0000", "posterior": "_0001"}
BONE_REGION_NAMES = {
    0: "Background", 1: "Skull", 2: "Cervical Vert", 3: "Thoracic Vert", 4: "Ribs", 5: "Sternum",
    6: "Clavicle", 7: "Scapula", 8: "Humerus", 9: "Lumbar Vert", 10: "Sacrum", 11: "Pelvis", 12: "Femur",
}


def read_grayscale(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def split_map(dataset_name: str) -> dict[str, str]:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    mapping = {}
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        mapping[case_id] = split
    return mapping


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    splits = split_map(spec.dataset_name)
    case_ids = sorted(splits.keys())
    log.info(f"{len(case_ids)} cases total")

    adapter = WBBSLesionAdapter(model, view="anterior", lesion_target="malignant")

    counts = {
        "train_val": {"benign": np.zeros(13, dtype=np.int64), "malignant": np.zeros(13, dtype=np.int64)},
        "test": {"benign": np.zeros(13, dtype=np.int64), "malignant": np.zeros(13, dtype=np.int64)},
    }

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 250 == 0:
                log.info(f"{index}/{len(case_ids)} cases processed")
            split_group = "test" if splits[case_id] == "test" else "train_val"
            for view, suffix in VIEWS.items():
                other_suffix = "_0001" if suffix == "_0000" else "_0000"
                anterior_path = dataset_root / "imagesTr" / f"{case_id}_0000.png"
                posterior_path = dataset_root / "imagesTr" / f"{case_id}_0001.png"
                anterior = read_grayscale(anterior_path)
                posterior = read_grayscale(posterior_path)
                prepared = prepare_wbbs_pair(anterior, posterior).to(device)
                height, width = prepared.original_hw

                adapter.view = view
                adapter.crop_hw = (height, width)
                logits = adapter.forward(prepared.image)
                probabilities = adapter.probabilities(logits)
                predicted = probabilities.argmax(dim=1)[0].cpu().numpy()

                bone = read_label(dataset_root / "labelsTr" / "bone" / f"{case_id}{suffix}.png")
                benign_bone_values = bone[predicted == 1]
                malignant_bone_values = bone[predicted == 2]
                counts[split_group]["benign"] += np.bincount(benign_bone_values, minlength=13)[:13]
                counts[split_group]["malignant"] += np.bincount(malignant_bone_values, minlength=13)[:13]

    lines = ["# Task 4 (Q1): predicted-lesion region pattern, train/val vs test", ""]
    lines.append(f"{MODEL_NAME}, both views, predicted lesion class vs ground-truth bone region.")
    lines.append("")
    csv_rows = []
    for group_name in ("train_val", "test"):
        benign_counts = counts[group_name]["benign"]
        malignant_counts = counts[group_name]["malignant"]
        total_malignant = int(malignant_counts.sum())
        total_benign = int(benign_counts.sum())
        lines.append(f"## {group_name} (total malignant px: {total_malignant}, total benign px: {total_benign})")
        lines.append("")
        lines.append("| Region | Benign px | Malignant px | Malignant share of region | Region share of all malignant |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        region_rows = []
        for region_id in range(13):
            benign = int(benign_counts[region_id])
            malignant = int(malignant_counts[region_id])
            total = benign + malignant
            malignant_share = malignant / total if total else float("nan")
            region_share = malignant / total_malignant if total_malignant else float("nan")
            region_rows.append((region_id, benign, malignant, malignant_share, region_share))
            csv_rows.append(
                {
                    "split_group": group_name,
                    "region_id": region_id,
                    "region_name": BONE_REGION_NAMES[region_id],
                    "benign_pixels": benign,
                    "malignant_pixels": malignant,
                    "malignant_share_of_region": malignant_share,
                    "region_share_of_all_malignant": region_share,
                }
            )
        for region_id, benign, malignant, malignant_share, region_share in sorted(region_rows, key=lambda r: -(r[1] + r[2])):
            lines.append(
                f"| {BONE_REGION_NAMES[region_id]} | {benign} | {malignant} | {malignant_share:.4f} | {region_share:.4f} |"
            )
        lines.append("")

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "predicted_lesion_region_bias_nnunet_multihead.md").write_text(report, encoding="utf-8")
    with (OUTPUT_ROOT / "predicted_lesion_region_bias_nnunet_multihead.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info(OUTPUT_ROOT / "predicted_lesion_region_bias_nnunet_multihead.csv")


if __name__ == "__main__":
    main()
