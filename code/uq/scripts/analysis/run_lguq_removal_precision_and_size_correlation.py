"""Task 1: TP/FP breakdown among LGUQ-removed regions.
Task 2: LGUQ score vs lesion region size correlation.
Both from existing filtered_records.jsonl, nnunet_multihead anterior malignant test split. No inference.
"""
import json

import numpy as np
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

RECORDS_PATH = WBBS_FILTERING / "nnunet_multihead" / "lguq" / "test" / "anterior" / "malignant" / "filtered_records.jsonl"
OUTPUT_ROOT = EVALUATIONS / "lguq_removal_precision_nnunet_multihead_anterior_malignant"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

records = [json.loads(line) for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines()]

removed_tp = removed_fp = kept_tp = kept_fp = 0
areas = []
scores = []
for record in records:
    for region in record["regions"]:
        is_tp = region["ground_truth_overlap_pixels"] > 0
        if region["kept"]:
            kept_tp += is_tp
            kept_fp += not is_tp
        else:
            removed_tp += is_tp
            removed_fp += not is_tp
        areas.append(region["area"])
        scores.append(region["raw_score"])

total_removed = removed_tp + removed_fp
total_regions = total_removed + kept_tp + kept_fp
areas = np.array(areas, dtype=np.float64)
scores = np.array(scores, dtype=np.float64)
pearson_r = float(np.corrcoef(areas, scores)[0, 1])
log_pearson_r = float(np.corrcoef(np.log1p(areas), np.log1p(scores))[0, 1])

lines = [
    "# Task 1: TP/FP breakdown among LGUQ-removed regions",
    "",
    f"nnunet_multihead, anterior, malignant, test split. Total regions: {total_regions}.",
    "",
    f"Removed (kept=false): {total_removed} regions -> {removed_tp} true positive, {removed_fp} false positive",
    f"  - {removed_fp / total_removed:.4f} of removed regions were false positives (the intended target)",
    f"  - {removed_tp / total_removed:.4f} of removed regions were true positives (the cost)",
    f"Kept (kept=true): {kept_tp + kept_fp} regions -> {kept_tp} true positive, {kept_fp} false positive",
    "",
    f"Of all {removed_fp + kept_fp} false positive regions in the unfiltered prediction, "
    f"{removed_fp} ({removed_fp / (removed_fp + kept_fp):.4f}) were caught and removed.",
    f"Of all {removed_tp + kept_tp} true positive regions, "
    f"{removed_tp} ({removed_tp / (removed_tp + kept_tp):.4f}) were wrongly discarded as the cost of that filtering.",
    "",
    "# Task 2: LGUQ score vs lesion region size correlation",
    "",
    f"n={len(areas)} regions. Pearson r(area, raw_score) = {pearson_r:.4f}. "
    f"Pearson r(log area, log raw_score) = {log_pearson_r:.4f}.",
    f"Area range: {areas.min():.0f}-{areas.max():.0f} px. Score range: {scores.min():.2f}-{scores.max():.2f}.",
]
report = "\n".join(lines)
log.info(report)
(OUTPUT_ROOT / "lguq_removal_and_size_correlation.md").write_text(report, encoding="utf-8")
