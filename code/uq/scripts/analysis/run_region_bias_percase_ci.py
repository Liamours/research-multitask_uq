"""Closes a gap flagged in exploratory-uq-analyses.md section 8.6/8.7: the region-malignancy-share
table (run_predicted_region_bias_check.py) only saved pixel counts pooled across the whole test
split, not per-case, so no case-level bootstrap CI was possible. This reruns the same computation
(nnunet_multihead, both views, test split, predicted lesion class vs ground-truth bone region) but saves
one row per case, then case-resamples to get a 95% CI per region on malignant_share_of_region.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from wbbs_lguq.paths import ANALYSES, NNUNET_RAW

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_predicted_region_bias_check import BONE_REGION_NAMES, VIEWS, read_grayscale, read_label
from wbbs_lguq.evaluation.significance import bootstrap_ci
from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = ANALYSES / "nnunetv2"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
NUM_REGIONS = 13


def test_case_ids(dataset_name: str) -> list[str]:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    case_ids = []
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        if split == "test":
            case_ids.append(case_id)
    return case_ids


def malignant_share_statistic(region_id: int):
    def statistic(rows: np.ndarray) -> float:
        # rows: [n_cases, 26] = 13 benign counts then 13 malignant counts, summed per resample
        totals = rows.sum(axis=0)
        benign = totals[region_id]
        malignant = totals[NUM_REGIONS + region_id]
        total = benign + malignant
        return malignant / total if total else float("nan")

    return statistic


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)
    log.info(f"{len(case_ids)} test cases")

    adapter = WBBSLesionAdapter(model, view="anterior", lesion_target="malignant")
    per_case_rows = []

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 50 == 0:
                log.info(f"{index}/{len(case_ids)} cases processed")
            benign_counts = np.zeros(NUM_REGIONS, dtype=np.int64)
            malignant_counts = np.zeros(NUM_REGIONS, dtype=np.int64)
            for view, suffix in VIEWS.items():
                anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
                posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
                prepared = prepare_wbbs_pair(anterior, posterior).to(device)
                height, width = prepared.original_hw
                adapter.view = view
                adapter.crop_hw = (height, width)
                logits = adapter.forward(prepared.image)
                probabilities = adapter.probabilities(logits)
                predicted = probabilities.argmax(dim=1)[0].cpu().numpy()

                bone = read_label(dataset_root / "labelsTr" / "bone" / f"{case_id}{suffix}.png")
                benign_counts += np.bincount(bone[predicted == 1], minlength=NUM_REGIONS)[:NUM_REGIONS]
                malignant_counts += np.bincount(bone[predicted == 2], minlength=NUM_REGIONS)[:NUM_REGIONS]

            per_case_rows.append({"case_id": case_id, "benign_counts": benign_counts, "malignant_counts": malignant_counts})

    csv_path = OUTPUT_ROOT / "predicted_lesion_region_bias_nnunet_multihead_percase.csv"
    fieldnames = ["case_id"] + [f"benign_{r}" for r in range(NUM_REGIONS)] + [f"malignant_{r}" for r in range(NUM_REGIONS)]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_case_rows:
            writer.writerow({
                "case_id": row["case_id"],
                **{f"benign_{r}": int(row["benign_counts"][r]) for r in range(NUM_REGIONS)},
                **{f"malignant_{r}": int(row["malignant_counts"][r]) for r in range(NUM_REGIONS)},
            })

    matrix = np.array([
        list(row["benign_counts"]) + list(row["malignant_counts"]) for row in per_case_rows
    ], dtype=np.float64)

    pooled_benign = matrix[:, :NUM_REGIONS].sum(axis=0)
    pooled_malignant = matrix[:, NUM_REGIONS:].sum(axis=0)

    lines = [
        "# Predicted-lesion region pattern, per-case with bootstrap CI (nnunet_multihead, test split)",
        "",
        f"n={len(case_ids)} test cases, both views pooled per case (same computation as "
        "run_predicted_region_bias_check.py's test-split table, section 5, but with one row saved "
        "per case so malignant_share_of_region can get a case-level 95% bootstrap CI, 2000 resamples).",
        "",
        "| Region | Benign px | Malignant px | Malignant share | 95% CI |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    region_order = sorted(range(NUM_REGIONS), key=lambda r: -(pooled_benign[r] + pooled_malignant[r]))
    for region_id in region_order:
        benign = int(pooled_benign[region_id])
        malignant = int(pooled_malignant[region_id])
        total = benign + malignant
        point = malignant / total if total else float("nan")
        ci_low, ci_high = bootstrap_ci(matrix, malignant_share_statistic(region_id), resamples=2000, seed=0)
        lines.append(
            f"| {BONE_REGION_NAMES[region_id]} | {benign} | {malignant} | {point:.4f} | "
            f"[{ci_low:.4f}, {ci_high:.4f}] |"
        )

    lines.append("")
    lines.append(
        f"Cross-check: pooled counts must match the published test-split table (section 5) exactly, "
        f"e.g. Skull: {int(pooled_benign[1])} benign / {int(pooled_malignant[1])} malignant px "
        f"(published share 19.0%, this pooled share {pooled_malignant[1] / (pooled_benign[1] + pooled_malignant[1]):.4f})."
    )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "predicted_lesion_region_bias_nnunet_multihead_percase.md").write_text(report, encoding="utf-8")
    log.info(csv_path)


if __name__ == "__main__":
    main()
