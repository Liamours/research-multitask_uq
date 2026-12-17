"""Post-hoc improvement ablation: does a technique measurably help, Dice/FPvol/FNvol per model?

metrics/<model>/test_metrics.json (baseline) + metrics/<model>_cleaned/test_metrics.json (Phase 2
small-component cleanup applied, see scripts/evaluation/run_cleanup_ablation.py)
  -> paired comparison -> analyses/evaluations/posthoc_improvement/cleanup_ablation.{csv,md}

Only reports models that actually have a `_cleaned` metrics file: run_cleanup_ablation.py must be
run for a model first. Silently listing every registered model regardless of coverage would
misrepresent which ones have actually been measured. One technique (cleanup) today; TTA and
ensembling need GPU and are not in this table yet - each would add its own `_tta`/`_ensembled`
metrics folder for this script to pick up the same way, once available.
"""
from __future__ import annotations

import csv
import json

from wbbs_lguq import runlog
from wbbs_lguq.paths import EVALUATIONS, METRICS

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "posthoc_improvement"


def _lesion_summary(metrics_path) -> dict:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    lesion = data["tasks"]["lesion"]
    rows = lesion["per_case_view_label"]
    return {
        "dice_all": lesion["pixel_mean"]["dice"],
        "dice_benign": lesion["by_label"]["benign"]["dice"],
        "dice_malignant": lesion["by_label"]["malignant"]["dice"],
        "fp_volume": sum(row["fp"] for row in rows),
        "fn_volume": sum(row["fn"] for row in rows),
    }


def main() -> None:
    rows = []
    for cleaned_path in sorted(METRICS.glob("*_cleaned/test_metrics.json")):
        model = cleaned_path.parent.name.removesuffix("_cleaned")
        baseline_path = METRICS / model / "test_metrics.json"
        if not baseline_path.is_file():
            log.info(f"skip {model}: no baseline metrics at {baseline_path}")
            continue
        baseline = _lesion_summary(baseline_path)
        cleaned = _lesion_summary(cleaned_path)
        rows.append({"model": model, "baseline": baseline, "cleaned": cleaned})
        log.info(f"{model}: dice {baseline['dice_all']:.5f} -> {cleaned['dice_all']:.5f}, "
                 f"FPvol {baseline['fp_volume']} -> {cleaned['fp_volume']}, "
                 f"FNvol {baseline['fn_volume']} -> {cleaned['fn_volume']}")

    if not rows:
        raise SystemExit(
            "No *_cleaned/test_metrics.json found - run "
            "scripts/evaluation/run_cleanup_ablation.py first."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_ROOT / "cleanup_ablation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "setting", "dice_all", "dice_benign", "dice_malignant",
                         "fp_volume", "fn_volume"])
        for row in rows:
            for setting in ("baseline", "cleaned"):
                s = row[setting]
                writer.writerow([row["model"], setting, s["dice_all"], s["dice_benign"],
                                 s["dice_malignant"], s["fp_volume"], s["fn_volume"]])

    lines = [
        "# Post-hoc improvement ablation: small-component cleanup",
        "",
        "`remove_small_components` applied to each model's saved test predictions, with a "
        "per-view, per-class `min_pixels` cutoff fit on validation as the smallest true-positive "
        "region area (`viz.records.fit_min_pixels_threshold`) - by construction never discards a "
        "*validation* true positive (test is a different split; see caveat below). See "
        "`scripts/evaluation/run_cleanup_ablation.py`.",
        "",
        "| Model | Setting | Dice (all) | Dice (benign) | Dice (malignant) | FPvol | FNvol |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        for setting in ("baseline", "cleaned"):
            s = row[setting]
            lines.append(
                f"| {row['model']} | {setting} | {s['dice_all']:.5f} | {s['dice_benign']:.5f} | "
                f"{s['dice_malignant']:.5f} | {s['fp_volume']} | {s['fn_volume']} |"
            )
    lines.extend([
        "",
        "Caveat: the fitted cutoff is the *literal minimum* validation true-positive area, so it "
        "degrades to 1 pixel (a no-op - `remove_small_components` treats `min_pixels<=1` as a "
        "pass-through) whenever validation contains even one single-pixel true positive, which this "
        "dataset's overlap-based true-positive matching (any overlap >=1 pixel counts) makes common. "
        "Where the fitted cutoff is above 1, the technique has been observed to trade a small number "
        "of false-positive lesions for an even smaller number of true-positive lesions on the test "
        "split (the safety guarantee is validation-only), with a pixel-level Dice/FPvol/FNvol effect "
        "too small to matter at this sample size.",
    ])
    (OUTPUT_ROOT / "cleanup_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"wrote {csv_path} and its .md counterpart")


if __name__ == "__main__":
    main()
