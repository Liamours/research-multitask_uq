"""Attention concentration maps for the three SegFormer models.

No attention analysis existed for this project before. This adds one, with three constraints stated
up front because they limit what may be claimed.

**The default kernel silently returns nothing.** HuggingFace defaults to the `sdpa` attention
implementation, which cannot return attention weights: asking for them yields an empty list rather
than an error. This script switches the backbone to `eager` and then verifies, on the first case of
every run, that the prediction is unchanged. The check looks at the class probabilities and the
predicted label map rather than the raw hidden state; see `verify_kernel_swap` for why the hidden
state is the wrong thing to gate on.

**These are not attention rollout.** MiT uses efficient self-attention with spatial reduction, so the
maps are rectangular rather than square: at stage 1 each of 32,768 query positions attends to 512
reduced key positions. Rollout, which multiplies square token-to-token matrices along depth, does not
apply. Only the final stage is square, and there at 32 tokens for a 1024x512 input.

**What is measured is concentration, not attribution.** Per-query attention entropy answers "how
focused is this position's attention", which is a different question from "which input drove the
prediction". Grad-CAM answers the second. Do not present the two as interchangeable.

The attention grid spans both views, because the model consumes the anterior and posterior pair
concatenated along width. The grid is sliced to the requested view before anything is measured. This
is the same trap that produced near-zero Grad-CAM correlations before it was found.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW, VISUALIZATIONS
from wbbs_lguq import runlog
from wbbs_lguq.xai import attention_entropy, verify_kernel_swap

log = runlog.configure(__file__)

NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"
OUTPUT_ROOT = EVALUATIONS / "segformer_attention"
MAP_ROOT = VISUALIZATIONS / "segformer_attention"

MODELS = ("segformer_single", "segformer_multihead", "segformer_multidecoder")
VIEWS = ("anterior", "posterior")
LESION_CLASSES = {"benign": 1, "malignant": 2}


def test_case_ids() -> list[str]:
    path = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "split_seed42.csv"
    return [
        line.strip().split(",")[1]
        for line in path.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip().split(",")[2] == "test"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cases", type=int, default=100,
                        help="Cases used for the correlation. Eager attention is memory heavy.")
    parser.add_argument("--example-cases", type=int, default=4,
                        help="Cases whose full-resolution maps are saved as images.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MAP_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device={device}, cuda_available={torch.cuda.is_available()}")

    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    case_ids = test_case_ids()[: args.max_cases]
    example_ids = set(case_ids[: args.example_cases])
    rows = []

    for model_name in MODELS:
        for view in VIEWS:
            log.info(f"=== {model_name} / {view} ===")
            resolved = resolve_lesion_model("segformer", model_name, view=view,
                                            lesion_target="malignant", device=device)

            first_image = resolved.prepare(
                dataset_root / "imagesTr" / f"{case_ids[0]}_0000.png",
                dataset_root / "imagesTr" / f"{case_ids[0]}_0001.png",
            )
            probability_shift, label_shift = verify_kernel_swap(resolved, first_image)
            log.info(f"  eager vs sdpa: max probability change {probability_shift:.3e}, "
                  f"labels changed on {label_shift:.4%} of pixels")
            if label_shift > 1e-3 or probability_shift > 5e-2:
                raise SystemExit(
                    f"{model_name}/{view}: switching to eager moved the prediction "
                    f"(probability {probability_shift:.3e}, labels {label_shift:.4%}). The maps "
                    "would not describe the model that produced the published results."
                )

            per_class_correlation = {name: [] for name in LESION_CLASSES}
            stage_means: dict[int, list[float]] = {s: [] for s in range(4)}

            for index, case_id in enumerate(case_ids):
                if index % 25 == 0:
                    log.info(f"  {index}/{len(case_ids)}")
                image = resolved.prepare(
                    dataset_root / "imagesTr" / f"{case_id}_0000.png",
                    dataset_root / "imagesTr" / f"{case_id}_0001.png",
                )
                with torch.no_grad():
                    logits = resolved.adapter.forward(image)
                    probabilities = resolved.adapter.probabilities(logits)
                    predicted = probabilities.argmax(dim=1)[0]
                target_hw = tuple(probabilities.shape[-2:])

                stage_maps, stage_block_means = attention_entropy(resolved, image, view)
                for stage, means in stage_block_means.items():
                    stage_means[stage].extend(means)

                if 0 not in stage_maps:
                    continue
                finest = F.interpolate(stage_maps[0][None, None], size=target_hw, mode="bilinear",
                                       align_corners=False)[0, 0]
                finest_flat = finest.numpy().ravel()
                for class_name, class_index in LESION_CLASSES.items():
                    mask = (predicted == class_index).cpu().numpy().ravel().astype(np.float64)
                    if mask.sum() == 0 or finest_flat.std() == 0:
                        continue
                    per_class_correlation[class_name].append(
                        float(np.corrcoef(finest_flat, mask)[0, 1])
                    )

                if case_id in example_ids:
                    destination = MAP_ROOT / f"{model_name}_{view}_{case_id}_attention_entropy.png"
                    array = finest.numpy()
                    array = (array - array.min()) / (array.max() - array.min() + 1e-8)
                    Image.fromarray((array * 255).astype(np.uint8), mode="L").save(destination)

            row = {"model": model_name, "view": view}
            for stage in range(4):
                values = stage_means[stage]
                row[f"stage{stage + 1}_mean_entropy"] = float(np.mean(values)) if values else float("nan")
            for class_name in LESION_CLASSES:
                values = per_class_correlation[class_name]
                row[f"{class_name}_n"] = len(values)
                row[f"{class_name}_r_vs_predicted"] = float(np.mean(values)) if values else float("nan")
            rows.append(row)
            log.info(f"  stage means: " + ", ".join(f"{row[f'stage{s+1}_mean_entropy']:.4f}" for s in range(4)))
            log.info(f"  entropy vs predicted mask: benign {row['benign_r_vs_predicted']:.4f} "
                  f"(n={row['benign_n']}), malignant {row['malignant_r_vs_predicted']:.4f} "
                  f"(n={row['malignant_n']})")

            del resolved
            if device.type == "cuda":
                torch.cuda.empty_cache()

    csv_path = OUTPUT_ROOT / "segformer_attention_test.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# SegFormer attention concentration, test split",
        "",
        f"{len(case_ids)} cases, three models, both views. Normalised per-query attention entropy: "
        "1.0 means attention is spread evenly over all key positions, 0.0 means it is on a single key.",
        "",
        "These are not attention rollout. MiT uses spatially reduced attention, so the maps are "
        "rectangular rather than square and rollout does not apply. Entropy measures how focused "
        "attention is, which is a different question from which input drove the prediction. Grad-CAM "
        "answers the second; see `segformer_interpretability_test.md` for those numbers.",
        "",
        "| Model | View | Stage 1 | Stage 2 | Stage 3 | Stage 4 | r, benign | r, malignant |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['view']} | "
            + " | ".join(f"{row[f'stage{s + 1}_mean_entropy']:.4f}" for s in range(4))
            + f" | {row['benign_r_vs_predicted']:.4f} | {row['malignant_r_vs_predicted']:.4f} |"
        )
    report = "\n".join(lines)
    log.info("\n" + report)
    (OUTPUT_ROOT / "segformer_attention_test.md").write_text(report, encoding="utf-8")
    log.info(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
