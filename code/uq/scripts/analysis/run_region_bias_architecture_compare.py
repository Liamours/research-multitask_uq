"""Task 5: CBAM predicted-region pattern (nnunetcbam_multihead, test split).
Task 6: single-task predicted-region pattern (nnunet_single, test split, bone labels borrowed
from Dataset260 by matching case_id since Dataset261 has no bone labels of its own).
Both compared against nnunet_multihead's test-split pattern from task 4.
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
BONE_LABEL_DATASET = "Dataset260_BS80KLesionBoneMT"
VIEWS = {"anterior": "_0000", "posterior": "_0001"}
BONE_REGION_NAMES = {
    0: "Background", 1: "Skull", 2: "Cervical Vert", 3: "Thoracic Vert", 4: "Ribs", 5: "Sternum",
    6: "Clavicle", 7: "Scapula", 8: "Humerus", 9: "Lumbar Vert", 10: "Sacrum", 11: "Pelvis", 12: "Femur",
}

MODELS_TO_RUN = ["nnunetcbam_multihead", "nnunet_single"]


def read_grayscale(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def test_case_ids(dataset_name: str) -> list[str]:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    case_ids = []
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        if split == "test":
            case_ids.append(case_id)
    return case_ids


def run_model(model_name: str, device: torch.device) -> dict[str, np.ndarray]:
    spec = get_wbbs_model_spec(model_name)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    image_root = NNUNET_RAW_ROOT / spec.dataset_name / "imagesTr"
    bone_root = NNUNET_RAW_ROOT / BONE_LABEL_DATASET / "labelsTr" / "bone"
    case_ids = test_case_ids(spec.dataset_name)
    log.info(f"{model_name}: {len(case_ids)} test cases")

    adapter = WBBSLesionAdapter(model, view="anterior", lesion_target="malignant")
    benign_counts = np.zeros(13, dtype=np.int64)
    malignant_counts = np.zeros(13, dtype=np.int64)

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 100 == 0:
                log.info(f"  {index}/{len(case_ids)}")
            for view, suffix in VIEWS.items():
                anterior = read_grayscale(image_root / f"{case_id}_0000.png")
                posterior = read_grayscale(image_root / f"{case_id}_0001.png")
                prepared = prepare_wbbs_pair(anterior, posterior).to(device)
                height, width = prepared.original_hw
                adapter.view = view
                adapter.crop_hw = (height, width)
                logits = adapter.forward(prepared.image)
                probabilities = adapter.probabilities(logits)
                predicted = probabilities.argmax(dim=1)[0].cpu().numpy()

                bone = read_label(bone_root / f"{case_id}{suffix}.png")
                benign_counts += np.bincount(bone[predicted == 1], minlength=13)[:13]
                malignant_counts += np.bincount(bone[predicted == 2], minlength=13)[:13]

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"benign": benign_counts, "malignant": malignant_counts}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_rows = []
    lines = ["# Tasks 5 and 6: predicted-region pattern, CBAM and single-task, test split", ""]

    for model_name in MODELS_TO_RUN:
        result = run_model(model_name, device)
        total_malignant = int(result["malignant"].sum())
        total_benign = int(result["benign"].sum())
        lines.append(f"## {model_name} (total malignant px: {total_malignant}, total benign px: {total_benign})")
        lines.append("")
        lines.append("| Region | Benign px | Malignant px | Malignant share of region | Region share of all malignant |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        region_rows = []
        for region_id in range(13):
            benign = int(result["benign"][region_id])
            malignant = int(result["malignant"][region_id])
            total = benign + malignant
            malignant_share = malignant / total if total else float("nan")
            region_share = malignant / total_malignant if total_malignant else float("nan")
            region_rows.append((region_id, benign, malignant, malignant_share, region_share))
            csv_rows.append(
                {
                    "model": model_name,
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
    (OUTPUT_ROOT / "predicted_lesion_region_bias_architecture_compare.md").write_text(report, encoding="utf-8")
    with (OUTPUT_ROOT / "predicted_lesion_region_bias_architecture_compare.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info(OUTPUT_ROOT / "predicted_lesion_region_bias_architecture_compare.csv")


if __name__ == "__main__":
    main()
