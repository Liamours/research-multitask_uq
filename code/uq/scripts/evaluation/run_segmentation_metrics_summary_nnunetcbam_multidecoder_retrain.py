"""Rebuild the nine-model segmentation summary with `a3_dual_decoder_cbam`'s slot sourced from the
retrained checkpoint instead of the original failed run.

Companion to `run_segmentation_metrics_summary.py`, not an edit to it. Per the project owner's
decision (`context/general/retrain-default-swap-status.md`), the retrained checkpoint is the default
representation of nnU-Net + CBAM, multi-task-decoder everywhere in the manuscript now, full
replacement rather than a footnote next to the original. `load_rows` globs every
`per_case_{split}*.csv` under the matrix output root and both files exist side by side there
(`per_case_test_nnunet_a3_dual_decoder_cbam.csv`, the original; `per_case_test_nnunet_nnunetcbam_multidecoder.csv`,
the retrain), so this drops the original's rows, relabels the retrain's rows into the
`a3_dual_decoder_cbam` slot, and hands the result to the original's own `configuration_table`/
`rank_tests`/`PROSE_NAMES`/`MODEL_ORDER` unchanged. Still nine slots, not a tenth model; the
`(backend, model)` key downstream code groups and looks up by is deliberately not the same string as
which checkpoint actually produced the numbers, the same relationship `model` and `model_label` already
have in `nine_model_comparison.py`. Writes to the SAME output path as the original
(`summary_{split}.md`), a real overwrite rather than a new suffixed file, because a rank test over
"the nine models" is defined over exactly nine slots and is supposed to be regenerated when what fills
a slot changes; the pre-swap version is preserved under a dated backup before this first ran.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_segmentation_metrics_summary import (  # noqa: E402
    MODEL_ORDER, OUTPUT_ROOT, PROSE_NAMES, configuration_table, load_rows, rank_tests,
)

from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

REPLACED = ("nnunet", "a3_dual_decoder_cbam")
SOURCE = ("nnunet", "nnunetcbam_multidecoder")


def load_rows_with_retrain_swap(split: str) -> list[dict]:
    rows = load_rows(split)
    swapped: list[dict] = []
    source_count = 0
    for row in rows:
        key = (row["backend"], row["model"])
        if key == REPLACED:
            continue
        if key == SOURCE:
            row = dict(row)
            row["model"] = REPLACED[1]
            source_count += 1
        swapped.append(row)
    if source_count == 0:
        raise RuntimeError(
            f"No rows found for {SOURCE}; run run_segmentation_metrics_matrix_nnunetcbam_multidecoder_retrain.py first."
        )
    log.info(f"Swapped {source_count} rows from {SOURCE} into the {REPLACED} slot.")
    return swapped


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--resamples", type=int, default=2000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    rows = load_rows_with_retrain_swap(args.split)
    models_present = {(r["backend"], r["model"]) for r in rows}
    missing = [m for m in MODEL_ORDER if m not in models_present]

    lines = [
        f"# Segmentation metrics across all nine models ({args.split} split)",
        "",
        "**nnU-Net + CBAM, multi-task-decoder is sourced from the retrained checkpoint "
        "(`nnunetcbam_multidecoder`), not the original failed run.** See "
        "`context/general/retrain-default-swap-status.md` and "
        "`context/experiments/retraining-and-variance-bridge.md` section 0 for the framework and "
        "hardware confound that applies to this model's numbers.",
        "",
        f"{len(models_present)} of {len(MODEL_ORDER)} registered models present, "
        f"{len(rows)} per-case rows. Means carry a 95% percentile bootstrap CI over cases "
        f"({args.resamples} resamples). Boundary metrics are nan when either mask is empty and are "
        "averaged nan-aware, with the count of cases where they were defined shown as n=.",
        "",
        "Normalized surface Dice uses a 2.0 px tolerance, a stated reporting choice rather than a "
        "derived constant; see `metrics/boundary.py`. Distances are in pixels, not millimetres, "
        "because the source PNGs carry no spacing metadata.",
        "",
    ]
    if missing:
        lines.append(
            "Missing models, run the matrix script for their backend: "
            + ", ".join(f"{b}/{m}" for b, m in missing)
        )
        lines.append("")

    lines.append("## Lesion-present cases only")
    lines.append("")
    lines.append(
        "The table that describes segmentation quality. Cases where the selected class is absent "
        "from the ground truth are excluded, because Dice and IoU award 1.0 for correctly predicting "
        "nothing and those free perfect scores otherwise dominate the mean."
    )
    lines.append("")
    lines.extend(configuration_table(rows, lesion_present_only=True, resamples=args.resamples))

    lines.append("")
    lines.append("## All cases")
    lines.append("")
    lines.append(
        "Kept for continuity with the filtering results in "
        "`context/uq/baseline-comparison-results.md`, which use this convention. Read the "
        "lesion-present table above for segmentation quality."
    )
    lines.append("")
    lines.extend(configuration_table(rows, lesion_present_only=False, resamples=args.resamples))

    lines.append("")
    lines.append("## Nine-model rank tests (lesion-present cases)")
    lines.append("")
    lines.append(
        "Friedman omnibus with the Nemenyi post-hoc critical difference, per view and lesion class, "
        "over cases where every model has a finite score. Average rank 1 is best. A rank test "
        "measures how consistently one model beats another and not by how much, so read it next to "
        "the effect sizes in the tables above rather than on its own."
    )
    lines.extend(rank_tests(rows, lesion_present_only=True))

    report = "\n".join(lines)
    output_path = OUTPUT_ROOT / f"summary_{args.split}.md"
    output_path.write_text(report, encoding="utf-8")
    log.info(report)
    log.info(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
