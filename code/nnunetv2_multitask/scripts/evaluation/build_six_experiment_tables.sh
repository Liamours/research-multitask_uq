#!/usr/bin/env bash
# Builds the six-experiment best-checkpoint tables (val and test) as CSV and Markdown from the evaluation summaries.
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"
python3 - "$WORKSPACE/analyses/evaluations" <<'PY'
import csv, os, sys
root = sys.argv[1]
runs = [
    ("A1 lesion-only", "a1_lesion_only_100epoch_best_latest", "A1_lesion_only_best"),
    ("A1 lesion-only + CBAM", "a1_lesion_only_cbam_100epoch_best_latest", "A1_lesion_only_cbam_best"),
    ("A2 dual-head", "a2_dual_head_100epoch_best_latest", "A2_dual_head_best"),
    ("A2 dual-head + CBAM", "a2_dual_head_cbam_100epoch_best_latest", "A2_dual_head_cbam_best"),
    ("A3 dual-decoder", "a3_dual_decoder_100epoch_best_latest", "A3_dual_decoder_best"),
    ("A3 dual-decoder + CBAM", "a3_dual_decoder_cbam_100epoch_best_latest", "A3_dual_decoder_cbam_best"),
]
fields = ["lesion_dice", "lesion_benign_dice", "lesion_malignant_dice", "lesion_sensitivity", "lesion_specificity", "lesionwise_f1",
          "lesion_froc_llf", "lesion_froc_fp_per_case", "bone_dice", "bone_sensitivity", "bone_specificity"]
rows = {"val": [], "test": []}
for model, summary, run_id in runs:
    table = list(csv.DictReader(open(os.path.join(root, summary, "summary.csv"), encoding="utf-8-sig")))
    for split in ("val", "test"):
        match = [r for r in table if r["model"] == run_id and r["split"] == split]
        if len(match) != 1:
            sys.exit(f"Expected one best-checkpoint row for {model} on {split}.")
        row = {"model": model, "split": split}
        for f in fields:
            row[f] = float(match[0][f]) if match[0].get(f) not in (None, "") else None
        rows[split].append(row)
headers = ["Model", "Lesion Dice", "Benign Dice", "Malignant Dice", "Lesion Sens.", "Lesion Spec.", "Lesion-wise F1", "FROC LLF", "FROC FP/case", "Bone Dice", "Bone Sens.", "Bone Spec."]
def fmt(v): return "N/A" if v is None else f"{v:.4f}"
def table(rs):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rs:
        lines.append("| " + " | ".join([r["model"]] + [fmt(r[f]) for f in fields]) + " |")
    return "\n".join(lines)
for split in ("val", "test"):
    with open(os.path.join(root, f"six_experiment_best_{split}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "split"] + fields)
        w.writeheader()
        w.writerows(rows[split])
md = f"# Six-experiment best-checkpoint evaluation\n\n## Validation\n\n{table(rows['val'])}\n\n## Test\n\n{table(rows['test'])}\n"
open(os.path.join(root, "six_experiment_best_val_test.md"), "w", encoding="utf-8").write(md)
PY
