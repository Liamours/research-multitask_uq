"""Per-bone-region pixel overlap counts, split by lesion class (benign vs malignant).
Full dataset, both views, Dataset260_BS80KLesionBoneMT (has both lesion and bone labels).
Pure label-vs-label pixel comparison, no model inference.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from wbbs_lguq.paths import ANALYSES, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)

NNUNET_RAW_ROOT = NNUNET_RAW
DATASET_NAME = "Dataset260_BS80KLesionBoneMT"
OUTPUT_ROOT = ANALYSES / "nnunetv2"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

BONE_REGION_NAMES = {
    0: "Background",
    1: "Skull",
    2: "Cervical Vert",
    3: "Thoracic Vert",
    4: "Ribs",
    5: "Sternum",
    6: "Clavicle",
    7: "Scapula",
    8: "Humerus",
    9: "Lumbar Vert",
    10: "Sacrum",
    11: "Pelvis",
    12: "Femur",
}
VIEWS = ("_0000", "_0001")


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def main() -> None:
    dataset_root = NNUNET_RAW_ROOT / DATASET_NAME
    lesion_dir = dataset_root / "labelsTr" / "lesion"
    bone_dir = dataset_root / "labelsTr" / "bone"

    case_ids = sorted({path.stem.rsplit("_", 1)[0] for path in lesion_dir.glob("*.png")})
    log.info(f"{len(case_ids)} cases found under {lesion_dir}")

    benign_counts = np.zeros(13, dtype=np.int64)
    malignant_counts = np.zeros(13, dtype=np.int64)
    cases_processed = 0
    views_missing = 0

    for index, case_id in enumerate(case_ids):
        if index % 250 == 0:
            log.info(f"{index}/{len(case_ids)} cases processed")
        for suffix in VIEWS:
            lesion_path = lesion_dir / f"{case_id}{suffix}.png"
            bone_path = bone_dir / f"{case_id}{suffix}.png"
            if not lesion_path.is_file() or not bone_path.is_file():
                views_missing += 1
                continue
            lesion = read_label(lesion_path)
            bone = read_label(bone_path)
            if lesion.shape != bone.shape:
                raise ValueError(f"Shape mismatch for {case_id}{suffix}: {lesion.shape} vs {bone.shape}")

            benign_bone_values = bone[lesion == 1]
            malignant_bone_values = bone[lesion == 2]
            benign_counts += np.bincount(benign_bone_values, minlength=13)[:13]
            malignant_counts += np.bincount(malignant_bone_values, minlength=13)[:13]
        cases_processed += 1

    log.info(f"Cases processed: {cases_processed}, view files missing: {views_missing}")

    total_benign = int(benign_counts.sum())
    total_malignant = int(malignant_counts.sum())

    rows = []
    for region_id in range(13):
        benign = int(benign_counts[region_id])
        malignant = int(malignant_counts[region_id])
        total = benign + malignant
        rows.append(
            {
                "region_id": region_id,
                "region_name": BONE_REGION_NAMES[region_id],
                "benign_pixels": benign,
                "malignant_pixels": malignant,
                "total_pixels": total,
                "benign_share_of_region": benign / total if total else float("nan"),
                "malignant_share_of_region": malignant / total if total else float("nan"),
                "region_share_of_all_benign": benign / total_benign if total_benign else float("nan"),
                "region_share_of_all_malignant": malignant / total_malignant if total_malignant else float("nan"),
            }
        )

    csv_path = OUTPUT_ROOT / "lesion_type_by_bone_region.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Lesion type by bone region, full dataset pixel intersection",
        "",
        f"{cases_processed} cases, both views, {DATASET_NAME}. Off-bone (region 0, background) pixels are",
        "lesion pixels that do not overlap any bone region at all.",
        "",
        f"Total benign lesion pixels: {total_benign}. Total malignant lesion pixels: {total_malignant}.",
        "",
        "| Region | Benign px | Malignant px | Malignant share of region | Region share of all malignant | Region share of all benign |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: -r["total_pixels"]):
        lines.append(
            f"| {row['region_name']} | {row['benign_pixels']} | {row['malignant_pixels']} | "
            f"{row['malignant_share_of_region']:.4f} | {row['region_share_of_all_malignant']:.4f} | "
            f"{row['region_share_of_all_benign']:.4f} |"
        )
    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "lesion_type_by_bone_region.md").write_text(report, encoding="utf-8")
    log.info(csv_path)


if __name__ == "__main__":
    main()
