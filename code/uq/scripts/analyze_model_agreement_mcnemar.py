"""Paired agreement between two models on the same lesions: McNemar's test.

For every ground-truth lesion instance-group (one case, one view, one class, at least one true
lesion present), whether each model detected at least one of them
(``binary_any_gt_detected``, from the shared nnUNetv2_evaluate_multitask evaluator). Joining two
models on this gives a 2x2 paired table per stratum: both detected, both missed, model-A-only,
model-B-only. McNemar's exact test asks whether the two discordant cells (one model right, the
other wrong, on the same lesion) are asymmetric, i.e. whether one model is systematically better
on the cases where they disagree, not just on average.

metrics/{model}/test_metrics.json (per-case-view-label rows, both backends via the shared
evaluator) -> this script -> analyses/evaluations/model_agreement/mcnemar_{model_a}_vs_{model_b}.md
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from wbbs_lguq.evaluation.significance import benjamini_hochberg, mcnemar_exact_test
from wbbs_lguq.paths import EVALUATIONS, METRICS

# Only models with real, non-degenerate trained checkpoints as of 2026-08-29. nnunetcbam_single is
# excluded: it collapsed to predicting pure background
# (context/experiments/nnunetcbam-single-training-collapse.md), every comparison against it would
# just show "the other model wins everywhere," not an informative agreement pattern.
MODELS = ("nnunet_single", "segformer_single")
NAMES = {"nnunet_single": "nnU-Net, single-task", "segformer_single": "SegFormer, single-task"}


def load_detection_rows(model: str) -> pd.DataFrame:
    """One row per (case_id, view, label_name) with at least one true lesion present."""
    with (METRICS / model / "test_metrics.json").open(encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["tasks"]["lesion"]["lesionwise_per_case_view_label"]
    df = pd.DataFrame(rows)
    df = df[df["gt_lesions"] > 0][["case_id", "view", "label_name", "binary_any_gt_detected"]].copy()
    df = df.rename(columns={"binary_any_gt_detected": model})
    return df


def main() -> None:
    OUT = EVALUATIONS / "model_agreement"
    OUT.mkdir(parents=True, exist_ok=True)

    per_model = [load_detection_rows(model) for model in MODELS]
    joined = per_model[0]
    for other in per_model[1:]:
        joined = joined.merge(other, on=["case_id", "view", "label_name"], how="inner")

    lines = ["# Paired model agreement, McNemar's exact test, test split\n",
             "For every ground-truth-positive (case, view, class) stratum, whether each model "
             "detected at least one true lesion there. Discordant pairs (`a_only`/`b_only`) are "
             "cases where exactly one model succeeded; McNemar's exact test asks whether that "
             "asymmetry is significant, not whether the average detection rate differs.\n"]
    lines.append("| Model A | Model B | View | Class | n | Both detect | Both miss | "
                 "A only | B only | p (two-sided) | p (BH-adjusted) |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    results = []
    for model_a, model_b in combinations(MODELS, 2):
        for view in ("anterior", "posterior"):
            for label_name in ("benign", "malignant"):
                sub = joined[(joined["view"] == view) & (joined["label_name"] == label_name)]
                if len(sub) == 0:
                    continue
                outcomes = sub[[model_a, model_b]].to_numpy()
                a_only, b_only, p_value = mcnemar_exact_test(outcomes)
                both_detect = int(np.sum((outcomes[:, 0] == 1) & (outcomes[:, 1] == 1)))
                both_miss = int(np.sum((outcomes[:, 0] == 0) & (outcomes[:, 1] == 0)))
                results.append({
                    "model_a": model_a, "model_b": model_b, "view": view, "label_name": label_name,
                    "n": len(sub), "both_detect": both_detect, "both_miss": both_miss,
                    "a_only": a_only, "b_only": b_only, "p_value": p_value,
                })

    results_df = pd.DataFrame(results)
    results_df["p_adjusted"] = benjamini_hochberg(results_df["p_value"].to_numpy())

    for _, r in results_df.iterrows():
        lines.append(f"| {NAMES[r['model_a']]} | {NAMES[r['model_b']]} | {r['view']} | "
                     f"{r['label_name']} | {r['n']} | {r['both_detect']} | {r['both_miss']} | "
                     f"{r['a_only']} | {r['b_only']} | {r['p_value']:.4f} | {r['p_adjusted']:.4f} |")

    text = "\n".join(lines) + "\n"
    (OUT / "mcnemar_agreement.md").write_text(text, encoding="utf-8")
    results_df.to_csv(OUT / "mcnemar_agreement.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
