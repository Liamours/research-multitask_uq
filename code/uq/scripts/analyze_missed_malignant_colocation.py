"""Co-location check for the substituted-class finding.

When a model predicts no malignant region on a case that has one, it has been observed to
predict a benign region somewhere in the same view in nearly every such case. That was measured
at the view level; whether the benign prediction sits at the missed malignant lesion, rather
than elsewhere in the view, was not.

For every case where a model's true-positive malignant region count is zero and the ground
truth holds at least one malignant region, this checks whether any predicted-benign pixel
overlaps the ground-truth malignant footprint directly, and separately after a small dilation to
allow for boundary disagreement rather than requiring exact overlap.

metrics/{model}/test_metrics.json (per-case rows, both backends via the shared
nnUNetv2_evaluate_multitask evaluator), inferences/{nnunet,segformer}/... (predicted masks) ->
this script -> analyses/evaluations/missed_malignant_colocation/{per_case_colocation.csv,
missed_malignant_colocation.md}
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation

from wbbs_lguq.paths import EVALUATIONS, INFERENCES, METRICS, NNUNET_LESION_ONLY_DATASET

NNUNET_RAW = NNUNET_LESION_ONLY_DATASET
OUT = EVALUATIONS / "missed_malignant_colocation"
DILATION_PX = 5  # boundary slack, well under the coarsest 43-pixel region seen anywhere

# Only models with real, non-degenerate trained checkpoints as of 2026-08-29. nnunetcbam_single is
# excluded: it collapsed to predicting pure background
# (context/experiments/nnunetcbam-single-training-collapse.md), so every malignant case would count
# as "missed" with no benign prediction either, not an informative result. multihead/multidecoder
# variants for both backends have not been retrained under this session's pipeline yet.
NNUNET_PRED_ROOTS = {
    "nnunet_single": INFERENCES / "nnunet" / "nnunet_single" / "test" / "lesion",
}
SEGFORMER_PRED_ROOTS = {
    "segformer_single": INFERENCES / "segformer" / "single_task" / "test",
}
METRICS_FILES = {
    "nnunet_single": METRICS / "nnunet_single" / "test_metrics.json",
    "segformer_single": METRICS / "segformer_single" / "test_metrics.json",
}
NAMES = {
    "nnunet_single": "nnU-Net, single-task",
    "segformer_single": "SegFormer, single-task",
}


def load_gt(case: str, view: str) -> np.ndarray:
    suffix = "0000" if view == "anterior" else "0001"
    return np.array(Image.open(NNUNET_RAW / "labelsTr" / "lesion" / f"{case}_{suffix}.png"))


def load_nnunet_pred(root, case: str, view: str) -> np.ndarray:
    return np.array(Image.open(root / view / f"{case}.png"))


def load_segformer_pred(root, case: str, view: str) -> np.ndarray:
    return np.array(Image.open(root / case / f"lesion_{view}.png"))


def load_missed_malignant_rows(model: str) -> pd.DataFrame:
    """Per-case-view rows where a model missed every ground-truth malignant region."""
    with METRICS_FILES[model].open(encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["tasks"]["lesion"]["lesionwise_per_case_view_label"]
    df = pd.DataFrame(rows)
    missed = df[(df["label_name"] == "malignant") & (df["gt_lesions"] > 0) & (df["tp_lesions"] == 0)].copy()
    missed["model"] = model
    return missed[["model", "case_id", "view"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    missed = pd.concat([load_missed_malignant_rows(model) for model in METRICS_FILES], ignore_index=True)

    rows = []
    for _, r in missed.iterrows():
        key = r["model"]
        is_nnunet = key in NNUNET_PRED_ROOTS
        root = NNUNET_PRED_ROOTS.get(key) if is_nnunet else SEGFORMER_PRED_ROOTS.get(key)
        gt = load_gt(r["case_id"], r["view"])
        pred = load_nnunet_pred(root, r["case_id"], r["view"]) if is_nnunet \
            else load_segformer_pred(root, r["case_id"], r["view"])
        gt_malignant = gt == 2
        pred_benign = pred == 1
        direct = bool(np.logical_and(gt_malignant, pred_benign).any())
        dilated = binary_dilation(gt_malignant, iterations=DILATION_PX)
        near = bool(np.logical_and(dilated, pred_benign).any())
        pred_any_benign = bool(pred_benign.any())
        rows.append({"model": key, "case_id": r["case_id"], "view": r["view"],
                    "predicted_benign_anywhere": pred_any_benign,
                    "predicted_benign_overlaps_missed_lesion": direct,
                    "predicted_benign_overlaps_within_5px": near})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_case_colocation.csv", index=False)

    lines = ["# Co-location check for the substituted-class finding, test split\n",
             f"For every case where a model's true-positive malignant region count is zero and "
             f"the ground truth holds at least one malignant region, whether the model still "
             f"predicts a benign region anywhere in the view, whether that benign prediction "
             f"overlaps the missed malignant footprint directly, and whether it does after a "
             f"{DILATION_PX} pixel dilation.\n"]
    lines.append("| Model | View | Missed cases | Predicted benign anywhere | "
                 "Overlaps missed lesion directly | Overlaps within 5px |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for key in NAMES:
        for view in ("anterior", "posterior"):
            sub = df[(df["model"] == key) & (df["view"] == view)]
            n = len(sub)
            if n == 0:
                continue
            any_b = sub["predicted_benign_anywhere"].sum()
            direct_n = sub["predicted_benign_overlaps_missed_lesion"].sum()
            near_n = sub["predicted_benign_overlaps_within_5px"].sum()
            lines.append(f"| {NAMES[key]} | {view} | {n} | {any_b} ({100*any_b/n:.0f}\\%) | "
                         f"{direct_n} ({100*direct_n/n:.0f}\\%) | "
                         f"{near_n} ({100*near_n/n:.0f}\\%) |")

    lines.append(f"\n## Pooled across {len(NAMES)} model(s) and both views\n")
    n = len(df)
    any_b = df["predicted_benign_anywhere"].sum()
    direct_n = df["predicted_benign_overlaps_missed_lesion"].sum()
    near_n = df["predicted_benign_overlaps_within_5px"].sum()
    lines.append(f"Missed cases: {n}. Predicted benign anywhere in the view: {any_b} "
                 f"({100*any_b/n:.1f}\\%). Overlaps the missed lesion directly: {direct_n} "
                 f"({100*direct_n/n:.1f}\\%). Overlaps within {DILATION_PX} px: {near_n} "
                 f"({100*near_n/n:.1f}\\%).\n")

    text = "\n".join(lines) + "\n"
    (OUT / "missed_malignant_colocation.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
