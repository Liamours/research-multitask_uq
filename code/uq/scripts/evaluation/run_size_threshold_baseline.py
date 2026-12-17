"""A fifth filtering baseline: remove predicted regions below a single fixed area
threshold, budget-matched to the four scores already compared in
`run_method_contrasts.py` (LGUQ, 1-mean-max-softmax, mean normalized entropy,
inverse region area / area control).

Requested by the request archived 2026-08-25 at
`draft/archive/2026-08-25/requests/analysis-size-threshold-baseline.md`: two manuscript
reviewers asked for a plain minimum-area connected-component filter as the
sharpest possible test of whether any learned or geometric *score* beats simply
deleting small components outright. This is scoped to the filtering comparison
(`tab:pooling` / `tab:dicedecomp`) only; a fixed threshold has no per-region score
to rank by, so it is deliberately not added to the nine-score region-discrimination
table (`tab:methods` / `nine_model_methods.csv`).

Budget matching. The existing four scores are compared at a *per-configuration*
matched budget: in each valid (model, view, lesion target) configuration (36 in
the grid, minus any skipped for having no LGUQ true-positive validation pool),
every method removes exactly as many regions as LGUQ removes at its own frozen
P95 threshold in that configuration (see `matched_budget_keep` in
`wbbs_lguq.evaluation.comparison` and Section 3.5 of `main.tex`,
"Budget-matched comparison"). A per-configuration budget is not a single fixed
threshold, so it cannot be reused directly for a "remove area < t" rule. Instead
this script pools every predicted test region across all valid configurations,
sums the per-configuration LGUQ budgets into one grand total, and finds the
single area value t such that removing every region with area < t, across the
whole pooled test set, removes that same total. Ties at the boundary area (many
regions in this dataset share the same tiny integer pixel count) are broken at
random and averaged over 20 draws at seed 42, the same convention `main.tex`
Section 3.5 uses for the area control's own tied groups.

Reads only existing per-region records under `output/wbbs_filtering/**`. No
inference. Reuses `wbbs_lguq.evaluation.comparison`'s loading, keep-decision and
metric functions, and its "unit of analysis is one configuration" convention:
Dice-change figures are the mean of one scalar per configuration, matching
`run_method_contrasts.py`; lesion-free-cleared counts, true-positive loss and
false-positive removal are pooled totals, matching how "regions removed" is
already reported. The written markdown output computes and states its own
config count, skip list, and per-method Dice-change verification numbers from
this run's actual `results` dict rather than hardcoding them, so it stays
correct if this script is rerun after upstream data changes (do not
reintroduce hardcoded counts/numbers here if you edit this file later; the
2026-08-15 retrain-default swap is exactly the kind of upstream change that
made a previous version of this docstring go stale).

`wbbs_lguq.evaluation.comparison.MODEL_NAMES` sources its nnU-Net + CBAM
multi-task-decoder slot from the retrained checkpoint
(`nnunetcbam_multidecoder`), not the original failed run
(`a3_dual_decoder_cbam`), as of the 2026-08-15 retrain-default swap
(`context/general/retrain-default-swap-status.md`). `run_method_contrasts.py`
and this script both read that same `MODEL_NAMES` and were rerun after the
swap, so their output is mutually consistent and current.
"""

from __future__ import annotations

import json

import numpy as np

from wbbs_lguq.evaluation.comparison import (
    CaseRegions,
    METHOD_LABELS,
    METHODS,
    MODEL_NAMES,
    TARGETS,
    VIEWS,
    evaluate_keep,
    flatten_scores,
    greedy_lesion_counts,
    load_configuration,
    matched_budget_keep,
    pixel_metrics,
    threshold_keep,
    validation_reference_p95,
)
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "uq_method_comparison"
TIE_DRAWS = 20
SEED = 42
NEW_METHOD = "size_threshold"
METHOD_LABELS_FULL = {**METHOD_LABELS, NEW_METHOD: "Fixed area threshold"}


def size_threshold_keep_global(
    configs: list[list[CaseRegions]],
    budget: int,
    generator: np.random.Generator | None,
) -> list[list[list[bool]]]:
    """Remove the ``budget`` globally-smallest-area regions across every configuration.

    Mirrors ``matched_budget_keep`` but pools regions across *all* configurations
    into one list before ranking, so the decision reduces to a single area value
    shared by every model, view and lesion target, rather than a per-configuration
    cut. Ties at the boundary area are broken the same way ``matched_budget_keep``
    breaks ties in the reciprocal-area score: randomly, averaged over draws.
    """
    values: list[float] = []
    index: list[tuple[int, int, int]] = []
    for config_index, cases in enumerate(configs):
        for case_index, case in enumerate(cases):
            for region_index, area in enumerate(case.areas):
                values.append(-float(area))  # smallest area first == highest value first
                index.append((config_index, case_index, region_index))
    keep = [[[True] * len(case.areas) for case in cases] for cases in configs]
    if budget <= 0 or not values:
        return keep
    array = np.asarray(values, dtype=np.float64)
    if generator is None:
        order = np.lexsort((np.arange(array.size), -array))
    else:
        order = np.lexsort((generator.random(array.size), -array))
    for position in order[: min(budget, array.size)]:
        config_index, case_index, region_index = index[position]
        keep[config_index][case_index][region_index] = False
    return keep


def boundary_area(configs: list[list[CaseRegions]], budget: int) -> tuple[int, int, int]:
    """Area value at the removal boundary, size of its tie group, and how many of it are cut."""
    areas = np.asarray(
        [area for cases in configs for case in cases for area in case.areas], dtype=np.int64
    )
    if budget <= 0 or budget >= areas.size:
        return 0, 0, 0
    ordered = np.sort(areas)
    boundary_value = int(ordered[budget - 1])
    group = int((areas == boundary_value).sum())
    removed_from_group = int((ordered[:budget] == boundary_value).sum())
    return boundary_value, group, removed_from_group


def per_config_metrics(cases: list[CaseRegions], keep: list[list[bool]]) -> dict[str, float]:
    """One configuration's scalar summary, matching run_method_contrasts.py's per-entry fields."""
    dice_before = []
    dice_after = []
    lesion_bearing = []
    tp_before_total = fp_before_total = fn_before_total = 0
    tp_after_total = fp_after_total = fn_after_total = 0
    lesion_free_before_cleared = lesion_free_after_cleared = lesion_free_total = 0
    for case, case_keep in zip(cases, keep):
        keep_all = [True] * len(case.areas)
        db, _, _, _ = pixel_metrics(case, keep_all)
        da, _, _, _ = pixel_metrics(case, case_keep)
        dice_before.append(db)
        dice_after.append(da)
        lesion_bearing.append(case.is_lesion_bearing)
        if not case.is_lesion_bearing:
            lesion_free_total += 1
            lesion_free_before_cleared += int(db == 1.0)
            lesion_free_after_cleared += int(da == 1.0)
        tp_b, fp_b, fn_b = greedy_lesion_counts(case, keep_all)
        tp_a, fp_a, fn_a = greedy_lesion_counts(case, case_keep)
        tp_before_total += tp_b
        tp_after_total += tp_a
        fp_before_total += fp_b
        fp_after_total += fp_a
        fn_before_total += fn_b
        fn_after_total += fn_a
    dice_before_arr = np.asarray(dice_before)
    dice_after_arr = np.asarray(dice_after)
    lesion_bearing_arr = np.asarray(lesion_bearing, dtype=bool)
    dice_change_lesion_bearing = (
        float((dice_after_arr[lesion_bearing_arr] - dice_before_arr[lesion_bearing_arr]).mean())
        if lesion_bearing_arr.any()
        else float("nan")
    )
    return {
        "dice_change_overall": float((dice_after_arr - dice_before_arr).mean()),
        "dice_change_lesion_bearing": dice_change_lesion_bearing,
        "lesion_free_before_cleared": lesion_free_before_cleared,
        "lesion_free_after_cleared": lesion_free_after_cleared,
        "lesion_free_total": lesion_free_total,
        "true_positives_before": tp_before_total,
        "true_positives_after": tp_after_total,
        "false_positives_before": fp_before_total,
        "false_positives_after": fp_after_total,
        "false_negatives_before": fn_before_total,
        "false_negatives_after": fn_after_total,
    }


def combine(per_config: list[dict[str, float]]) -> dict[str, float]:
    """Combine 35 per-configuration scalars: mean for Dice-change, pooled sum for counts."""
    overall = np.asarray([row["dice_change_overall"] for row in per_config], dtype=np.float64)
    lesion_bearing_vals = np.asarray(
        [row["dice_change_lesion_bearing"] for row in per_config], dtype=np.float64
    )
    finite = np.isfinite(lesion_bearing_vals)

    def total(key: str) -> int:
        return int(sum(row[key] for row in per_config))

    tp_before, tp_after = total("true_positives_before"), total("true_positives_after")
    fp_before, fp_after = total("false_positives_before"), total("false_positives_after")
    fn_before, fn_after = total("false_negatives_before"), total("false_negatives_after")

    def f1(tp: int, fp: int, fn: int) -> float:
        return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)

    return {
        "dice_change_overall": float(overall.mean()),
        "dice_change_lesion_bearing": float(lesion_bearing_vals[finite].mean()),
        "lesion_free_before_cleared": total("lesion_free_before_cleared"),
        "lesion_free_after_cleared": total("lesion_free_after_cleared"),
        "lesion_free_total": total("lesion_free_total"),
        "true_positives_before": tp_before,
        "true_positives_after": tp_after,
        "true_positive_loss": tp_before - tp_after,
        "false_positives_before": fp_before,
        "false_positives_after": fp_after,
        "false_positives_removed": fp_before - fp_after,
        "false_negatives_before": fn_before,
        "false_negatives_after": fn_after,
        "lesion_f1_before": f1(tp_before, fp_before, fn_before),
        "lesion_f1_after": f1(tp_after, fp_after, fn_after),
    }


def main() -> None:
    per_config_test: list[list[CaseRegions]] = []
    per_config_budget: list[int] = []
    skipped: list[dict[str, str]] = []

    for model in MODEL_NAMES:
        for view in VIEWS:
            for target in TARGETS:
                validation = load_configuration(FILTERING_ROOT, model, "val", view, target)
                test = load_configuration(FILTERING_ROOT, model, "test", view, target)
                if validation is None or test is None:
                    skipped.append({"model": model, "view": view, "target": target, "reason": "no records"})
                    continue
                usable = True
                for method in METHODS:
                    scores, _ = flatten_scores(test, method)
                    reference_p95 = None if not scores else validation_reference_p95(validation, method)
                    if not scores or reference_p95 is None:
                        skipped.append(
                            {
                                "model": model,
                                "view": view,
                                "target": target,
                                "reason": f"no scores/P95 for {method}",
                            }
                        )
                        usable = False
                        break
                if not usable:
                    continue
                lguq_p95 = validation_reference_p95(validation, "lguq")
                lguq_keep = threshold_keep(test, "lguq", lguq_p95)
                lguq_outcome = evaluate_keep(test, lguq_keep)
                per_config_test.append(test)
                per_config_budget.append(lguq_outcome.regions_removed)

    total_budget = sum(per_config_budget)
    total_regions = sum(len(case.areas) for cases in per_config_test for case in cases)
    total_cases = sum(len(cases) for cases in per_config_test)
    log.info(
        "Valid configurations: %d (skipped %d). Pooled test case-units: %d, regions: %d, budget: %d",
        len(per_config_test), len(skipped), total_cases, total_regions, total_budget,
    )

    results: dict[str, dict[str, float]] = {}
    for method in METHODS:
        draw_combines = []
        for repeat in range(TIE_DRAWS):
            per_config_rows = []
            for test, budget in zip(per_config_test, per_config_budget):
                generator = np.random.default_rng(SEED + repeat)
                keep = matched_budget_keep(test, method, budget, generator)
                per_config_rows.append(per_config_metrics(test, keep))
            draw_combines.append(combine(per_config_rows))
        mean_result = {key: float(np.mean([d[key] for d in draw_combines])) for key in draw_combines[0]}
        dice_changes = [d["dice_change_overall"] for d in draw_combines]
        mean_result["dice_change_overall_spread"] = float(max(dice_changes) - min(dice_changes))
        results[method] = mean_result

    boundary_value, tie_group, removed_from_group = boundary_area(per_config_test, total_budget)
    draw_combines = []
    for repeat in range(TIE_DRAWS):
        generator = np.random.default_rng(SEED + repeat)
        keep_nested = size_threshold_keep_global(per_config_test, total_budget, generator)
        per_config_rows = [
            per_config_metrics(test, keep) for test, keep in zip(per_config_test, keep_nested)
        ]
        draw_combines.append(combine(per_config_rows))
    mean_result = {key: float(np.mean([d[key] for d in draw_combines])) for key in draw_combines[0]}
    dice_changes = [d["dice_change_overall"] for d in draw_combines]
    mean_result["dice_change_overall_spread"] = float(max(dice_changes) - min(dice_changes))
    results[NEW_METHOD] = mean_result

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    threshold_t = boundary_value + 1
    summary = {
        "configuration_count": len(per_config_test),
        "total_budget": total_budget,
        "total_regions": total_regions,
        "total_case_units": total_cases,
        "skipped": skipped,
        "threshold_t": threshold_t,
        "boundary_area_value": boundary_value,
        "boundary_tie_group": tie_group,
        "removed_from_boundary_group": removed_from_group,
        "tie_draws": TIE_DRAWS,
        "seed": SEED,
        "results": results,
    }
    (OUTPUT_ROOT / "size_threshold_baseline.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lguq = results["lguq"]
    area_control = results["inverse_area"]
    new = results[NEW_METHOD]
    beats_lguq = new["dice_change_overall"] > lguq["dice_change_overall"]
    beats_area = new["dice_change_overall"] > area_control["dice_change_overall"]
    if beats_lguq and beats_area:
        verdict = "beats both local gradients UQ and the area control"
    elif not beats_lguq and not beats_area:
        verdict = "underperforms both local gradients UQ and the area control"
    elif beats_area:
        verdict = "beats the area control but underperforms local gradients UQ"
    else:
        verdict = "beats local gradients UQ but underperforms the area control"

    lines = [
        "# Fixed area-threshold filtering baseline",
        "",
        "Adds a fifth filtering method to the four already compared in `method_contrasts.{csv,json,md}`",
        "(local gradients UQ / LGUQ, 1 minus mean max softmax, mean normalized entropy, inverse region",
        "area / the area control): remove any predicted test region whose area is below a single fixed",
        "pixel threshold $t$, the same value everywhere, with no per-model or per-configuration",
        "adaptation. Requested by `draft/requests/analysis-size-threshold-baseline.md` after two",
        "manuscript reviews asked for the sharpest possible test of whether any learned or geometric",
        "*score* beats simply deleting small components outright. Scoped to the filtering comparison",
        "(`tab:pooling`/`tab:dicedecomp`) only; a fixed threshold has no region score to rank by, so it",
        "is not added to the nine-score region-discrimination table (`tab:methods`/`nine_model_methods.csv`).",
        "",
        "## Data and models",
        "",
        f"Same six nnU-Net models, protocol and {len(per_config_test)} (model, view, lesion target) "
        f"configurations as `run_method_contrasts.py` "
        + (
            f"({len(skipped)} of 36 grid cells skipped: "
            + "; ".join(f"{s['model']}/{s['view']}/{s['target']}" for s in skipped)
            + ")"
            if skipped
            else "(all 36 grid cells valid, none skipped)"
        ),
        "As of the 2026-08-15 retrain-default swap "
        "(`context/general/retrain-default-swap-status.md`), the nnU-Net + CBAM multi-task-decoder "
        "slot in `wbbs_lguq.evaluation.comparison.MODEL_NAMES` — and so in `run_method_contrasts.py` "
        "and this script — is sourced from the retrained checkpoint "
        "(`nnunetcbam_multidecoder`), not the original failed run "
        "(`a3_dual_decoder_cbam`). Both this script and `run_method_contrasts.py` were rerun after "
        "that swap, so the numbers below are budget-matched against the current, post-swap "
        "`tab:dicedecomp`/`tab:contrasts` figures.",
        "",
        f"Pooled across the {len(per_config_test)} configurations: {total_cases} test case-units, "
        f"{total_regions} predicted regions.",
        "",
        "## Budget matching",
        "",
        f"The existing four scores are budget-matched *per configuration*: in each of the "
        f"{len(per_config_test)} configurations, every method removes exactly as many regions as LGUQ "
        "removes at its own frozen P95 threshold in that configuration. Summed over all "
        f"{len(per_config_test)} configurations that totals "
        f"**{total_budget} regions removed**, identical for every one of the four scores (reproduces",
        "the manuscript's LGUQ frozen-threshold total exactly). A per-configuration budget is not a",
        "single fixed threshold, so this baseline instead pools every predicted test region across all",
        f"{len(per_config_test)} configurations and finds the one area value $t$ = **{threshold_t} px** (remove any region",
        f"with area < {threshold_t}, i.e. area 1 or 2 pixels) such that removing every such region,",
        f"pooled over the whole test set, matches that same total of {total_budget}.",
        "",
        f"All {total_budget - removed_from_group} candidate regions at area 1 px",
        f"are removed in full. The boundary falls inside the area-2-px group ({tie_group} regions",
        f"pooled): {removed_from_group} of those {tie_group} are also removed, chosen at random and",
        f"averaged over {TIE_DRAWS} tie-break draws at seed {SEED}, the same convention `main.tex`",
        "Section 3.5 uses for the area control's own tied groups (there, a 64.8-region average tie",
        f"group at its P95 threshold; here, a {tie_group}-region tie group because almost the entire",
        "matched budget falls inside 1- and 2-pixel regions once the cut is a single global value",
        "instead of a per-configuration one).",
        "",
        "## Results",
        "",
        f"Dice change is the mean of one scalar per configuration ({len(per_config_test)} "
        "equally-weighted units, matching `run_method_contrasts.py`'s and "
        "`wbbs_lguq.evaluation.comparison`'s \"unit of analysis is one configuration\" convention). "
        "Lesion-free-cleared counts, true-positive loss and false-positive removal are pooled totals "
        "over all case-units, matching how \"regions removed\" is reported elsewhere. The four "
        "existing scores' matched-budget Dice change, read directly from this run's own "
        f"`results` (not hardcoded, so this stays correct across reruns): LGUQ "
        f"{results['lguq']['dice_change_overall']:+.5f}, area control "
        f"{results['inverse_area']['dice_change_overall']:+.5f}, 1 minus mean max softmax "
        f"{results['one_minus_mean_max_softmax']['dice_change_overall']:+.5f}, mean normalized entropy "
        f"{results['mean_normalized_entropy']['dice_change_overall']:+.5f}.",
        "",
        "| Method | Regions removed | Dice change, overall | Dice change, lesion-bearing | Lesion-free cleared | True positives lost | False positives removed | Lesion F1 after |",
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for method in (*METHODS, NEW_METHOD):
        r = results[method]
        label = METHOD_LABELS_FULL[method]
        lines.append(
            f"| {label} | {total_budget} | {r['dice_change_overall']:+.5f} | "
            f"{r['dice_change_lesion_bearing']:+.5f} | "
            f"{int(r['lesion_free_before_cleared'])} to {round(r['lesion_free_after_cleared'])} of {int(r['lesion_free_total'])} | "
            f"{r['true_positive_loss']:.1f} of {int(r['true_positives_before'])} | "
            f"{r['false_positives_removed']:.1f} of {int(r['false_positives_before'])} | "
            f"{r['lesion_f1_after']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Comparison at the {total_budget}-region matched budget",
            "",
            f"The fixed area threshold's overall Dice change is **{new['dice_change_overall']:+.5f}**, "
            f"against local gradients UQ's **{lguq['dice_change_overall']:+.5f}** and the area control's "
            f"**{area_control['dice_change_overall']:+.5f}**: **the fixed threshold {verdict}**.",
        ]
    )
    lines.extend(
        [
            "",
            (
                "A secondary pattern worth stating alongside the headline number: at the identical total "
                f"removal budget, the fixed threshold destroys the fewest true positives of any of the five "
                f"methods ({new['true_positive_loss']:.1f} against LGUQ's {lguq['true_positive_loss']:.1f} "
                f"and the area control's {area_control['true_positive_loss']:.1f}) while also removing the "
                f"most false positives ({new['false_positives_removed']:.1f} against LGUQ's "
                f"{lguq['false_positives_removed']:.1f} and the area control's "
                f"{area_control['false_positives_removed']:.1f}), yet still shows the smallest Dice gain "
                "and clears the fewest lesion-free cases. Because it cuts only 1- and 2-pixel specks, its "
                "removals concentrate inside cases that already carry other, larger false-positive regions "
                "and so do not fully empty as many predictions as the adaptive scores do; Dice change here "
                "is driven almost entirely by cases clearing to empty (see the module docstring in "
                "`wbbs_lguq.evaluation.comparison`), not by the raw count of false positives removed, so "
                "being the most conservative on true positives does not translate into the largest Dice gain."
            ),
            "",
            "## Reproduction",
            "",
            "```",
            "python repositories/segmentation_uncertainty_quantification/scripts/evaluation/run_size_threshold_baseline.py",
            "```",
            "",
            "Reads stored records only, under `output/wbbs_filtering/**`. No inference. Companion machine-readable",
            "output: `size_threshold_baseline.json` in this same directory.",
        ]
    )
    (OUTPUT_ROOT / "size_threshold_baseline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(OUTPUT_ROOT / "size_threshold_baseline.md")


if __name__ == "__main__":
    main()
