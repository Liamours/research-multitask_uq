"""Characterize which test cases the nine models fail, and whether failure is shared or
family-specific.

A failure is a lesion-present case on which a model returns Dice 0.0, meaning it recovered no
overlap at all. Cases are grouped by how many of the nine models fail them, and by which model
families do, so that "hard for every architecture" is separated from "hard for one family".

Writes a per-case table and a summary to output/analyses/failure_mode_characterization/.
"""
from __future__ import annotations

import pandas as pd

from wbbs_lguq.paths import WORKSPACE

METRICS = WORKSPACE / "output" / "evaluations" / "segmentation_metrics_matrix"
OUT = WORKSPACE / "output" / "analyses" / "failure_mode_characterization"

FAMILY = {
    ("nnunet", "nnunet_single"): "nnU-Net",
    ("nnunet", "nnunet_multihead"): "nnU-Net",
    ("nnunet", "nnunet_multidecoder"): "nnU-Net",
    ("nnunet", "nnunetcbam_single"): "nnU-Net + CBAM",
    ("nnunet", "nnunetcbam_multihead"): "nnU-Net + CBAM",
    ("nnunet", "a3_dual_decoder_cbam"): "nnU-Net + CBAM",
    ("segformer", "segformer_single"): "SegFormer",
    ("segformer", "segformer_multihead"): "SegFormer",
    ("segformer", "segformer_multidecoder"): "SegFormer",
}


# The two CBAM multi-task runs are reported in the paper as training failures. One of them
# predicts no anterior malignant region at all, so counting it as a "failure" on every such case
# makes "failed by every model" meaningless. The primary analysis therefore uses the seven runs
# that trained successfully; the all-nine view is reported beside it.
FAILED_RUNS = {("nnunet", "nnunetcbam_multihead"), ("nnunet", "a3_dual_decoder_cbam")}


def load(include_failed_runs: bool) -> pd.DataFrame:
    d = pd.concat(
        [pd.read_csv(METRICS / "per_case_test_nnunet.csv"),
         pd.read_csv(METRICS / "per_case_test_segformer.csv")],
        ignore_index=True,
    )
    d = d[d["target_pixels"] > 0].copy()
    if not include_failed_runs:
        keep = [(b, m) not in FAILED_RUNS for b, m in zip(d["backend"], d["model"])]
        d = d[keep].copy()
    d["family"] = [FAMILY[(b, m)] for b, m in zip(d["backend"], d["model"])]
    d["failed"] = d["dice"] == 0.0
    return d


def characterize(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    key = ["view", "lesion_class", "case_id"]
    n = d.groupby(["backend", "model"]).ngroups
    counts = d.groupby(key)["failed"].size()
    complete = counts[counts == n].index              # only cases every model scored
    d = d.set_index(key).loc[complete].reset_index()

    per_case = d.groupby(key).agg(
        n_failed=("failed", "sum"),
        target_pixels=("target_pixels", "first"),
        target_regions=("target_regions", "first"),
        best_dice=("dice", "max"),
        mean_dice=("dice", "mean"),
    )
    fam = (d.groupby(key + ["family"])["failed"].sum().unstack("family")
           / d.groupby(key + ["family"])["failed"].size().unstack("family"))
    per_case = per_case.join(fam.add_prefix("frac_failed_"))

    lines: list[str] = []
    total = len(per_case)
    lines.append(f"Models included: {n}. Cases scored by all of them: {total}\n")

    lines.append("## How many models fail each case\n")
    lines.append("| Models failing | Cases | Share |")
    lines.append("| ---: | ---: | ---: |")
    for k, c in per_case["n_failed"].value_counts().sort_index().items():
        lines.append(f"| {k} | {c} | {100 * c / total:.1f}% |")

    hard = per_case[per_case["n_failed"] == n]
    easy = per_case[per_case["n_failed"] == 0]
    lines.append(f"\n## Cases every model fails: {len(hard)} of {total} "
                 f"({100 * len(hard) / total:.1f}%)\n")
    if len(hard):
        lines.append("| Quantity | Failed by all | Failed by none |")
        lines.append("| --- | ---: | ---: |")
        lines.append(f"| Median lesion pixels | {hard['target_pixels'].median():.0f} "
                     f"| {easy['target_pixels'].median():.0f} |")
        lines.append(f"| Mean lesion pixels | {hard['target_pixels'].mean():.1f} "
                     f"| {easy['target_pixels'].mean():.1f} |")
        lines.append(f"| Median lesion regions | {hard['target_regions'].median():.0f} "
                     f"| {easy['target_regions'].median():.0f} |")

    lines.append("\n## Family-specific failure\n")
    lines.append("A case is family-specific if every model in one family fails it and no model "
                 "in either other family does.\n")
    lines.append("| Family | Cases it alone fails | Median lesion pixels |")
    lines.append("| --- | ---: | ---: |")
    cols = [c for c in per_case.columns if c.startswith("frac_failed_")]
    for c in cols:
        others = [o for o in cols if o != c]
        only = per_case[(per_case[c] == 1.0) & (per_case[others] == 0.0).all(axis=1)]
        med = f"{only['target_pixels'].median():.0f}" if len(only) else "n/a"
        lines.append(f"| {c.replace('frac_failed_', '')} | {len(only)} | {med} |")

    lines.append("\n## By view and lesion class\n")
    lines.append("| View | Class | Cases | Failed by all | Failed by none |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for (v, c), g in per_case.groupby(level=["view", "lesion_class"]):
        lines.append(f"| {v} | {c} | {len(g)} | {(g['n_failed'] == n).sum()} "
                     f"| {(g['n_failed'] == 0).sum()} |")
    return per_case, lines


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = ["# Failure-mode characterization, test split\n",
             "A failure is a lesion-present case on which a model returns Dice 0.0.",
             "Source: output/evaluations/segmentation_metrics_matrix/per_case_test_*.csv\n"]
    for include, title in ((False, "Seven runs that trained successfully"),
                           (True, "All nine runs, including the two training failures")):
        per_case, lines = characterize(load(include))
        parts.append(f"\n# {title}\n")
        parts += lines
        if not include:
            per_case.to_csv(OUT / "per_case_failure_counts.csv")
    text = "\n".join(parts) + "\n"
    (OUT / "failure_mode_characterization.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
