"""Compare every UQ method across the decoder fission-point grid.

Run as a module so it stays inside the UQ lane:

    python -m wbbs_lguq.evaluation.fission_point_comparison

Separate from ``nine_model_comparison.py``, which is fixed to its own original nine models
("still nine slots, not a tenth model"). This module covers the newer late/early/earlymid/mid
fission-point models as their UQ scores (``scoring_run.py``) become available; grows by adding to
MODEL_ORDER below, never by touching the nine-model file. Shares the same region-discrimination
computation (``compute_method_comparison_rows``), not a second, drifting copy of it.
"""

from __future__ import annotations

import csv
import json
from typing import Sequence

from wbbs_lguq.evaluation.nine_model_comparison import compute_method_comparison_rows
from wbbs_lguq.paths import ANALYSES

OUTPUT_ROOT = ANALYSES / "evaluations" / "uq_method_comparison"

# Grows as each fission-point model's UQ scores (scoring_run.py) land. Prose labels match this
# project's own naming preference (late/early/earlymid/mid), not the older multihead/multidecoder
# registry names those checkpoints also resolve under.
MODEL_ORDER: tuple[tuple[str, str, str], ...] = (
    ("nnunet", "nnunet_late", "nnU-Net, Late Fission"),
    ("nnunet", "nnunet_early", "nnU-Net, Early Fission"),
    ("nnunet", "nnunet_earlymid", "nnU-Net, Early-Mid Fission"),
    ("nnunet", "nnunet_mid", "nnU-Net, Mid Fission"),
    ("nnunet", "nnunetcbam_multihead", "nnU-Net + CBAM, Late Fission"),
    ("nnunet", "nnunetcbam_multidecoder", "nnU-Net + CBAM, Early Fission"),
    ("nnunet", "nnunetcbam_earlymid", "nnU-Net + CBAM, Early-Mid Fission"),
    ("nnunet", "nnunetcbam_mid", "nnU-Net + CBAM, Mid Fission"),
    ("segformer", "segformer_late", "SegFormer, Late Fission"),
    ("segformer", "segformer_early", "SegFormer, Early Fission"),
    ("segformer", "segformer_mid", "SegFormer, Middle Fission"),
)


def main(argv: Sequence[str] | None = None) -> None:
    rows, skipped = compute_method_comparison_rows(MODEL_ORDER)
    if not rows:
        raise RuntimeError("No configuration produced a row; run scoring_run first.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (OUTPUT_ROOT / "fission_point_methods.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_ROOT / "fission_point_skipped.json").write_text(
        json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8"
    )

    covered = sorted({str(row["model"]) for row in rows})
    configuration_count = len({(row["model"], row["view"], row["lesion_target"]) for row in rows})
    lines = [
        f"# UQ methods across the fission-point grid, {len(covered)} model(s), held-out test split",
        "",
        f"Models covered: {', '.join(covered)}. Configurations: {configuration_count}.",
        "",
        "| Model | View | Class | Method | Test regions | Region AUC | Region FPR95 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: (str(r["model"]), str(r["view"]), str(r["lesion_target"]), str(r["method"]))):
        lines.append(
            f"| {row['model']} | {row['view']} | {row['lesion_target']} | {row['method_label']} | "
            f"{row['test_regions']} | {row['region_auc']:.4f} | {row['region_fpr95']:.4f} |"
        )
    report = "\n".join(lines) + "\n"
    (OUTPUT_ROOT / "fission_point_methods.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
