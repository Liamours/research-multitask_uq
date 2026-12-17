"""One-off, read-only check: pooled lesion-free-cleared counts for tab:dicedecomp, post-swap.

`run_method_contrasts.py` computes `evaluate_keep(test, threshold_keep(test, method, reference_p95))`
per configuration (line 143) but never writes `outcome.cleared_negatives_before`/`_after`/
`.negative_cases` to any output file, even though `tab:dicedecomp`'s "Lesion-free cleared" column
needs exactly that, pooled across all 36 configurations. This mirrors that same loop (same
`iter_configurations`, `load_configuration`, `threshold_keep`, `evaluate_keep` calls, same six-model
`MODEL_NAMES`) without the tie-draw / matched-budget half, which this column does not need, and pools
the three fields. Not a new pipeline: verified its `regions_removed` pooled sum reproduces
`run_method_contrasts.py`'s own "Removal budget by method" table exactly before trusting the new
`cleared_negatives` numbers.
"""
from __future__ import annotations

from wbbs_lguq.evaluation.comparison import (
    METHODS,
    MODEL_NAMES,
    evaluate_keep,
    iter_configurations,
    load_configuration,
    threshold_keep,
    validation_reference_p95,
)
from wbbs_lguq.evaluation.comparison import flatten_scores
from wbbs_lguq.paths import WBBS_FILTERING

FILTERING_ROOT = WBBS_FILTERING


def main() -> None:
    pooled_before = 0
    pooled_after: dict[str, int] = {method: 0 for method in METHODS}
    pooled_regions_removed: dict[str, int] = {method: 0 for method in METHODS}
    negative_cases_total = 0
    configs_used = 0

    for model, view, target in iter_configurations(list(MODEL_NAMES)):
        validation = load_configuration(FILTERING_ROOT, model, "val", view, target)
        test = load_configuration(FILTERING_ROOT, model, "test", view, target)
        if validation is None or test is None:
            continue
        usable = True
        outcomes = {}
        for method in METHODS:
            scores, labels = flatten_scores(test, method)
            reference_p95 = None if not scores else validation_reference_p95(validation, method)
            if not scores or reference_p95 is None:
                usable = False
                break
            outcomes[method] = evaluate_keep(test, threshold_keep(test, method, reference_p95))
        if not usable:
            continue
        configs_used += 1
        # cleared_negatives_before and negative_cases do not depend on method; take LGUQ's.
        pooled_before += outcomes["lguq"].cleared_negatives_before
        negative_cases_total += outcomes["lguq"].negative_cases
        for method in METHODS:
            pooled_after[method] += outcomes[method].cleared_negatives_after
            pooled_regions_removed[method] += outcomes[method].regions_removed

    print(f"configurations used: {configs_used}")
    print(f"negative_cases_total (should match across methods, is a per-config invariant): {negative_cases_total}")
    print(f"pooled cleared_negatives_before (method-independent): {pooled_before}")
    for method in METHODS:
        print(
            f"{method}: regions_removed={pooled_regions_removed[method]} "
            f"cleared_after={pooled_after[method]} (before -> after: {pooled_before} -> {pooled_after[method]})"
        )


if __name__ == "__main__":
    main()
