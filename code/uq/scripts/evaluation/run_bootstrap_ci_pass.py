"""Bootstrap CIs for the exploratory batch's genuinely per-case outputs. Reprocesses already-saved
CSVs; no GPU, no new inference.

Scope note: most of this batch's other tables (region-malignancy-share, ECE-by-region) only save
pixel counts aggregated across the whole split, not one row per case, so a valid case-level
bootstrap isn't retroactively possible for them (resampling pixels directly would be wrong, since
pixels within one case aren't independent draws). Only the two outputs below have a per-case row
and are bootstrapped here.
"""
from __future__ import annotations

import csv

import numpy as np


from wbbs_lguq.evaluation.significance import bootstrap_ci
from wbbs_lguq.paths import ANALYSES, EVALUATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)

AGREEMENT_CSV = (
    EVALUATIONS / "lguq_gradcam_agreement_nnunet_multihead_anterior_malignant"
    / "per_case_values.csv"
)
ISLAND_CSV = ANALYSES / "nnunetv2" / "lesion_induced_bone_island_nnunet_multihead.csv"
OUTPUT_ROOT = EVALUATIONS / "bootstrap_ci_pass"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    lines = ["# Bootstrap CIs for per-case exploratory-batch outputs", ""]

    with AGREEMENT_CSV.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lguq_scores = np.array([float(r["mean_lguq_raw_score"]) for r in rows])
    gradcam_r = np.array([float(r["gradcam_ground_truth_r"]) for r in rows])
    point_estimate = pearson_r(lguq_scores, gradcam_r)
    ci_low, ci_high = bootstrap_ci((lguq_scores, gradcam_r), pearson_r, resamples=2000, seed=0)
    lines += [
        "## LGUQ vs Grad-CAM agreement (nnunet_multihead, anterior, malignant, test split)",
        "",
        f"n={len(rows)} cases. Pearson r(mean LGUQ raw_score, Grad-CAM-to-ground-truth r) = "
        f"{point_estimate:.4f}, 95% bootstrap CI [{ci_low:.4f}, {ci_high:.4f}] (2000 case-level resamples).",
        f"CI excludes zero: {'no' if ci_low < 0 < ci_high else 'yes'} "
        f"— {'the negative-correlation finding is not a coincidence of this particular test split.' if not (ci_low < 0 < ci_high) else 'cannot rule out no real relationship at 95% confidence.'}",
        "",
    ]

    with ISLAND_CSV.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    island_fraction = np.array([float(r["island_in_lesion_fraction"]) for r in rows])
    hole_fraction = np.array([float(r["hole_in_lesion_fraction"]) for r in rows])
    island_point = float(np.mean(island_fraction))
    island_ci = bootstrap_ci(island_fraction, np.mean, resamples=2000, seed=0)
    hole_point = float(np.mean(hole_fraction))
    hole_ci = bootstrap_ci(hole_fraction, np.mean, resamples=2000, seed=0)
    lines += [
        "## Lesion-induced bone island/hole check (nnunet_multihead, anterior, malignant, test split)",
        "",
        f"n={len(rows)} cases with a predicted malignant pixel over a nonzero predicted bone label.",
        f"Mean per-case island-in-lesion fraction = {island_point:.4f}, 95% bootstrap CI "
        f"[{island_ci[0]:.4f}, {island_ci[1]:.4f}].",
        f"Mean per-case hole-in-lesion fraction = {hole_point:.4f}, 95% bootstrap CI "
        f"[{hole_ci[0]:.4f}, {hole_ci[1]:.4f}].",
        "",
        "Note this per-case mean differs from the pixel-pooled fraction reported in the original "
        "island/hole report (0.6008 island, 0.0046 hole): pixel-pooling weights each case by its "
        "region size, while this per-case mean weights every case equally. Both are valid; they "
        "answer slightly different questions (typical case vs typical pixel).",
        "",
        "## Not bootstrapped (no per-case data saved)",
        "",
        "Region-malignancy-share tables (Q1, CBAM/single-task comparison) and ECE-by-region tables "
        "only saved pixel counts pooled across the whole split, not one row per case. A valid "
        "case-level CI for those would require rerunning with per-case pixel counts saved, which "
        "is new work, not a reprocessing pass — out of scope here.",
    ]

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "bootstrap_ci_summary.md").write_text(report, encoding="utf-8")
    log.info(OUTPUT_ROOT / "bootstrap_ci_summary.md")


if __name__ == "__main__":
    main()
