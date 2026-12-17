"""One-off, read-only check: the single-draw range of the area control's matched-budget Dice
change as a fraction of local gradients UQ's, across the 20 seed-42 tie-break draws.

`run_method_contrasts.py` averages `matched_budget_keep`'s 20 draws per configuration
(`args.tie_draws=20`, `args.seed=42`) and only ever reports the mean across draws
(`tie_spread[method][0]`) and the spread (`max - min` of the per-configuration mean, not per-draw
pooled). Neither is the "how much does a single draw move the answer" figure `main.tex` states in
prose. This reproduces the same per-configuration, per-draw loop (same `iter_configurations`,
`load_configuration`, `threshold_keep`, `matched_budget_keep`, same `np.random.default_rng(seed +
repeat)` seeding, confirmed to reseed identically across configurations for the same `repeat`, so
"draw i" is well-defined pooled across all 36 configurations) and instead pools each draw's dice
change across all valid configurations (mean of one scalar per configuration, matching
`wbbs_lguq.evaluation.comparison`'s "unit of analysis is one configuration" convention), for LGUQ and
the area control specifically. LGUQ's own matched-budget tie group is a fixed singleton
(`method_contrasts.md`'s "Removal budget by method" table: LGUQ's mean boundary tie group is 1.0,
mean Dice spread 0.00000), so its pooled dice change is effectively draw-invariant and used as the
fixed denominator; only the area control's ratio to it varies by draw.
"""
from __future__ import annotations

import numpy as np

from wbbs_lguq.evaluation.comparison import (
    MODEL_NAMES,
    evaluate_keep,
    flatten_scores,
    iter_configurations,
    load_configuration,
    matched_budget_keep,
    threshold_keep,
    validation_reference_p95,
)
from wbbs_lguq.paths import WBBS_FILTERING

FILTERING_ROOT = WBBS_FILTERING
SEED = 42
TIE_DRAWS = 20
REFERENCE = "lguq"
TARGET = "inverse_area"


def main() -> None:
    per_config_test = []
    for model, view, target in iter_configurations(list(MODEL_NAMES)):
        validation = load_configuration(FILTERING_ROOT, model, "val", view, target)
        test = load_configuration(FILTERING_ROOT, model, "test", view, target)
        if validation is None or test is None:
            continue
        usable = True
        outcomes = {}
        for method in (REFERENCE, TARGET):
            scores, _labels = flatten_scores(test, method)
            reference_p95 = None if not scores else validation_reference_p95(validation, method)
            if not scores or reference_p95 is None:
                usable = False
                break
            outcomes[method] = evaluate_keep(test, threshold_keep(test, method, reference_p95))
        if not usable:
            continue
        budget = outcomes[REFERENCE].regions_removed
        per_config_test.append((test, budget))

    print(f"configurations used: {len(per_config_test)}")

    per_draw_ratio = []
    for repeat in range(TIE_DRAWS):
        lguq_changes = []
        area_changes = []
        for test, budget in per_config_test:
            generator = np.random.default_rng(SEED + repeat)
            lguq_outcome = evaluate_keep(test, matched_budget_keep(test, REFERENCE, budget, generator))
            generator = np.random.default_rng(SEED + repeat)
            area_outcome = evaluate_keep(test, matched_budget_keep(test, TARGET, budget, generator))
            lguq_changes.append(float((lguq_outcome.dice_after - lguq_outcome.dice_before).mean()))
            area_changes.append(float((area_outcome.dice_after - area_outcome.dice_before).mean()))
        pooled_lguq = float(np.mean(lguq_changes))
        pooled_area = float(np.mean(area_changes))
        ratio = pooled_area / pooled_lguq
        per_draw_ratio.append(ratio)
        print(f"draw {repeat} (seed {SEED + repeat}): LGUQ={pooled_lguq:.5f} area_control={pooled_area:.5f} ratio={ratio:.4f}")

    ratios = np.asarray(per_draw_ratio)
    print(f"\nMean of 20 draws: {ratios.mean():.4f} ({ratios.mean() * 100:.1f}%)")
    print(f"Range across 20 draws: {ratios.min():.4f} to {ratios.max():.4f} ({ratios.min()*100:.1f}% to {ratios.max()*100:.1f}%)")


if __name__ == "__main__":
    main()
