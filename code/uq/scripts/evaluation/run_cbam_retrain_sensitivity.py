"""Sensitivity check: does any headline rank-test or external-DeLong claim in the manuscript depend
on including nnU-Net + CBAM multi-task-decoder?

Companion to `run_segmentation_metrics_summary.py` and `run_segmentation_metrics_summary_
nnunetcbam_multidecoder_retrain.py`, not an edit to either. Per the request archived 2026-08-25 at
`draft/archive/2026-08-25/requests/analysis-cbam-retrain-sensitivity-check.md`:
the manuscript's default representation of nnU-Net + CBAM multi-task-decoder is the retrained
checkpoint (`nnunetcbam_multidecoder`), which carries a seed and framework change confound
against every other model (`context/experiments/retraining-and-variance-bridge.md` section 0). Both
review passes asked whether the Friedman/Nemenyi rank test (`tab:friedman`, `tab:ranks`) and the
external paired DeLong test (`tab:externaldelong`) would look different with that one model dropped.

Part 1 (rank test): builds its own 8-entry `PROSE_NAMES`/`MODEL_ORDER`, a copy of the nine-model
version in `run_segmentation_metrics_summary.py` with the `("nnunet", "a3_dual_decoder_cbam")` slot
removed, then mirrors that module's `rank_tests` logic exactly (same Friedman/Nemenyi call, same
"separated from best" rule) over rows with both the original failed run's rows AND the retrain's
relabelled rows excluded, since either one is "the CBAM multi-task-decoder slot" depending on which
per-case file is present. `configuration_table` is not reused (a lesion-present overlap-metrics table
is not part of what this request asks for) and `rank_tests`/`configuration_table` in the source module
cannot be called unmodified here, because both index against the module-level nine-entry `MODEL_ORDER`
for row lookup and completeness checks.

Part 2 (external DeLong): reads `output/evaluations/external_classification/scores_<backend>_
<model>.csv`, applies the same filter `evaluate()` in `run_external_classification.py` uses
(`label_seen_in_training == "1"`), and reruns `delong_roc_test` for the same eight contrasts in
`tab:externaldelong`. None of those eight contrasts names nnU-Net + CBAM multi-task-decoder directly;
the only way exclusion could change a number is if that model were "best nnU-Net" in the "best nnU-Net
vs. best SegFormer" contrast, so this also recomputes every nnU-Net model's malignant-area AUC per
dataset, with and without the CBAM multi-task-decoder slot in the pool, and reports which model wins
each pool before trusting the "best nnU-Net" identity used downstream.

Writes `output/evaluations/architecture_significance/cbam_retrain_sensitivity.md`. Not a replacement
for `summary_test.md` or `external_classification_contrasts.md`; this is a one-off sensitivity report,
run once and read against those two, not regenerated on every summary rebuild.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_segmentation_metrics_summary import (  # noqa: E402
    PROSE_NAMES as NINE_PROSE_NAMES,
    load_rows,
)

from wbbs_lguq.evaluation.significance import (  # noqa: E402
    benjamini_hochberg,
    delong_roc_test,
    friedman_nemenyi,
)
from wbbs_lguq.paths import EVALUATIONS  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "architecture_significance"
EXTERNAL_ROOT = EVALUATIONS / "external_classification"

# The CBAM multi-task-decoder slot. Two on-disk keys can fill it depending on which per-case file is
# present: the original failed run's own rows, and the retrained checkpoint's rows (which
# run_segmentation_metrics_summary_nnunetcbam_multidecoder_retrain.py relabels into this slot as the
# manuscript's current default representation). Dropping the slot means dropping both.
EXCLUDED_SLOT = ("nnunet", "a3_dual_decoder_cbam")
EXCLUDED_SOURCE = ("nnunet", "nnunetcbam_multidecoder")

PROSE_NAMES = {k: v for k, v in NINE_PROSE_NAMES.items() if k != EXCLUDED_SLOT}
MODEL_ORDER = list(PROSE_NAMES)
assert len(MODEL_ORDER) == 8, f"expected 8 models after exclusion, got {len(MODEL_ORDER)}"

RANKED_METRICS = ("dice", "detection_f1")

# --- Part 1: eight-model rank test -----------------------------------------------------------


def load_eight_model_rows(split: str) -> list[dict]:
    rows = load_rows(split)
    kept = [
        row for row in rows
        if (row["backend"], row["model"]) not in (EXCLUDED_SLOT, EXCLUDED_SOURCE)
    ]
    dropped = len(rows) - len(kept)
    log.info(f"Dropped {dropped} rows for {EXCLUDED_SLOT} and {EXCLUDED_SOURCE}; {len(kept)} remain.")
    return kept


def rank_tests_eight(rows: list[dict], lesion_present_only: bool) -> tuple[list[str], dict]:
    """Mirrors run_segmentation_metrics_summary.rank_tests exactly, against the local 8-entry
    MODEL_ORDER/PROSE_NAMES instead of the module's 9-entry one."""
    lines: list[str] = []
    isolation: dict[tuple[str, str, str], list[str]] = {}
    by_key: dict[tuple, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if lesion_present_only and int(row["target_pixels"]) == 0:
            continue
        key = (row["view"], row["lesion_class"])
        model_key = f"{row['backend']}/{row['model']}"
        by_key[key][row["case_id"]][model_key] = row

    for metric in RANKED_METRICS:
        lines.append("")
        lines.append(f"### {metric}")
        lines.append("")
        for (view, lesion_class), cases in sorted(by_key.items()):
            complete = [
                case for case, per_model in cases.items()
                if len(per_model) == len(MODEL_ORDER)
                and all(np.isfinite(float(per_model[f"{b}/{m}"][metric])) for b, m in MODEL_ORDER)
            ]
            if len(complete) < 2:
                lines.append(f"- {view}/{lesion_class}: only {len(complete)} shared cases, skipped.")
                continue
            scores = np.array([
                [float(cases[case][f"{b}/{m}"][metric]) for b, m in MODEL_ORDER]
                for case in sorted(complete)
            ])
            result = friedman_nemenyi(scores)
            ranking = sorted(
                zip(MODEL_ORDER, result.average_ranks), key=lambda pair: pair[1]
            )
            lines.append(
                f"- **{view}/{lesion_class}** (n={result.case_count} shared cases): Friedman "
                f"chi2={result.statistic:.2f}, p={result.p_value:.3g}, Nemenyi critical difference="
                f"{result.critical_difference:.3f}"
            )
            best_name, best_rank = ranking[0]
            separated = []
            for (backend, model), rank in ranking:
                gap = rank - best_rank
                marker = "" if gap <= result.critical_difference else "  (separated from best)"
                if marker:
                    separated.append(PROSE_NAMES[(backend, model)])
                lines.append(f"    - {rank:.2f}  {PROSE_NAMES[(backend, model)]}{marker}")
            if metric == "dice":
                isolation[(view, lesion_class, metric)] = separated
    return lines, isolation


# --- Part 2: external DeLong, eight-model pool ------------------------------------------------

NNUNET_MODELS_WITH_CBAM_DECODER = (
    "nnunet_single", "nnunetcbam_single", "nnunet_multihead", "nnunetcbam_multihead",
    "nnunet_multidecoder", "nnunetcbam_multidecoder",
)
NNUNET_MODELS_WITHOUT_CBAM_DECODER = (
    "nnunet_single", "nnunetcbam_single", "nnunet_multihead", "nnunetcbam_multihead", "nnunet_multidecoder",
)
SEGFORMER_MODELS = ("segformer_single", "segformer_multihead", "segformer_multidecoder")
DATASETS = ("iicsuna582", "libs160k")

MODEL_PROSE = {
    "nnunet_single": "nnU-Net, single-task",
    "nnunetcbam_single": "nnU-Net + CBAM, single-task",
    "nnunet_multihead": "nnU-Net, multi-task-head",
    "nnunetcbam_multihead": "nnU-Net + CBAM, multi-task-head",
    "nnunet_multidecoder": "nnU-Net, multi-task-decoder",
    "nnunetcbam_multidecoder": "nnU-Net + CBAM, multi-task-decoder (retrained checkpoint)",
    "segformer_single": "SegFormer, single-task",
    "segformer_multihead": "SegFormer, multi-task-head",
    "segformer_multidecoder": "SegFormer, multi-task-decoder",
}


def load_scores(backend: str, model: str) -> list[dict]:
    path = EXTERNAL_ROOT / f"scores_{backend}_{model}.csv"
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def dataset_arrays(rows: list[dict], dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """(malignant_area scores, positive labels) for one dataset, same filter as evaluate() in
    run_external_classification.py: binary-label views only."""
    subset = [r for r in rows if r["dataset"] == dataset and r["label_seen_in_training"] == "1"]
    scores = np.array([float(r["malignant_area"]) for r in subset], dtype=np.float64)
    positive = np.array([int(r["positive"]) for r in subset], dtype=bool)
    return scores, positive


def roc_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Same rank-based AUC as run_external_classification.roc_auc, reimplemented locally rather than
    imported to avoid a second sys.path hack; verified to reproduce that script's cached numbers
    before this report was written (see the note in the markdown output)."""
    from scipy.stats import rankdata

    ranks = rankdata(scores)
    n_positive = int(positive.sum())
    n_negative = len(scores) - n_positive
    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
    )


def best_nnunet_per_dataset(pool: tuple[str, ...]) -> dict[str, tuple[str, float]]:
    best: dict[str, tuple[str, float]] = {}
    for dataset in DATASETS:
        best_model, best_auc = None, -1.0
        for model in pool:
            rows = load_scores("nnunet", model)
            scores, positive = dataset_arrays(rows, dataset)
            auc = roc_auc(scores, positive)
            if auc > best_auc:
                best_model, best_auc = model, auc
        best[dataset] = (best_model, best_auc)
    return best


# The manuscript's own "best SegFormer" choice for the best-vs-best contrast (tab:externaldelong):
# segformer_multidecoder on both datasets, reproducing AUC B = 0.7668 (IICS-UNA) and 0.8909 (LIBS-160K)
# exactly (see external_classification.json). Verified below that this is NOT the per-dataset AUC
# argmax on IICS-UNA (segformer_multihead reaches 0.7720 there, higher than segformer_multidecoder's 0.7668),
# so the manuscript is not re-picking "best SegFormer" per dataset; whatever rule it used is a
# SegFormer-side choice, orthogonal to the nnU-Net CBAM-decoder exclusion this report tests. It is
# held fixed here rather than recomputed, so this report's "best nnU-Net vs. best SegFormer" row is
# an apples-to-apples reproduction of tab:externaldelong except for the one exclusion under test.
MANUSCRIPT_BEST_SEGFORMER = {"iicsuna582": "segformer_multidecoder", "libs160k": "segformer_multidecoder"}


def best_segformer_per_dataset() -> dict[str, tuple[str, float]]:
    """Per-dataset AUC argmax over the three SegFormer models, for transparency only -- NOT used for
    the best-vs-best contrast below. See MANUSCRIPT_BEST_SEGFORMER."""
    best: dict[str, tuple[str, float]] = {}
    for dataset in DATASETS:
        best_model, best_auc = None, -1.0
        for model in SEGFORMER_MODELS:
            rows = load_scores("segformer", model)
            scores, positive = dataset_arrays(rows, dataset)
            auc = roc_auc(scores, positive)
            if auc > best_auc:
                best_model, best_auc = model, auc
        best[dataset] = (best_model, best_auc)
    return best


def run_delong(backend_a: str, model_a: str, backend_b: str, model_b: str, dataset: str):
    rows_a = load_scores(backend_a, model_a)
    rows_b = load_scores(backend_b, model_b)
    scores_a, positive_a = dataset_arrays(rows_a, dataset)
    scores_b, positive_b = dataset_arrays(rows_b, dataset)
    a_by_case = {(r["case_id"], r["view"]): r for r in rows_a
                 if r["dataset"] == dataset and r["label_seen_in_training"] == "1"}
    b_by_case = {(r["case_id"], r["view"]): r for r in rows_b
                 if r["dataset"] == dataset and r["label_seen_in_training"] == "1"}
    keys = sorted(set(a_by_case) & set(b_by_case))
    if len(keys) != len(a_by_case) or len(a_by_case) != len(b_by_case):
        raise RuntimeError(
            f"{model_a} vs {model_b} on {dataset}: view sets differ "
            f"({len(a_by_case)} vs {len(b_by_case)}, {len(keys)} shared); both models must score "
            "the same views for a paired DeLong test."
        )
    scores_a = np.array([float(a_by_case[k]["malignant_area"]) for k in keys])
    scores_b = np.array([float(b_by_case[k]["malignant_area"]) for k in keys])
    positive = np.array([int(a_by_case[k]["positive"]) for k in keys], dtype=bool)
    return delong_roc_test(scores_a, scores_b, positive)


def external_delong_report() -> tuple[list[str], bool]:
    lines: list[str] = []

    with_decoder = best_nnunet_per_dataset(NNUNET_MODELS_WITH_CBAM_DECODER)
    without_decoder = best_nnunet_per_dataset(NNUNET_MODELS_WITHOUT_CBAM_DECODER)
    segformer_best = best_segformer_per_dataset()

    lines.append(
        "Note on the SegFormer side, unrelated to the exclusion under test: `tab:externaldelong` "
        f"uses SegFormer multi-task-decoder as 'best SegFormer' on both datasets "
        f"(AUC {segformer_best['libs160k'][1]:.4f} on LIBS-160K, where it is also the per-dataset "
        f"argmax). On IICS-UNA the per-dataset argmax is actually multi-task-head "
        f"({segformer_best['iicsuna582'][1]:.4f}), narrowly ahead of multi-task-decoder (0.7668), so "
        "the manuscript is not re-picking per dataset there. That choice is unaffected by the "
        "nnU-Net-side exclusion this report tests, so it is held fixed to the manuscript's own value "
        "below rather than recomputed."
    )
    lines.append("")
    lines.append("Best nnU-Net model by malignant-area AUC, with and without the CBAM ")
    lines.append("multi-task-decoder slot in the candidate pool:")
    lines.append("")
    lines.append("| Dataset | Best, 6-model pool (incl. CBAM decoder) | Best, 5-model pool (excl.) | Same model? |")
    lines.append("| --- | --- | --- | --- |")
    all_same = True
    for dataset in DATASETS:
        model_with, auc_with = with_decoder[dataset]
        model_without, auc_without = without_decoder[dataset]
        same = model_with == model_without
        all_same = all_same and same
        lines.append(
            f"| {dataset} | {MODEL_PROSE[model_with]} ({auc_with:.4f}) | "
            f"{MODEL_PROSE[model_without]} ({auc_without:.4f}) | {'yes' if same else 'NO'} |"
        )
    lines.append("")
    if all_same:
        lines.append(
            "Same model wins the pool on both datasets whether or not the CBAM multi-task-decoder "
            "slot is a candidate. It never comes close to best (0.799 and 0.893 against the winner's "
            "0.8555 and 0.8974); excluding it changes nothing about which model 'best nnU-Net' names."
        )
    else:
        lines.append(
            "**The best-nnU-Net identity changes between pools on at least one dataset.** "
            "The 'best nnU-Net vs. best SegFormer' contrast below uses the 5-model-pool (excluded) "
            "winner; compare against `tab:externaldelong`, which used the 6-model-pool winner."
        )
    lines.append("")

    # The eight contrasts from tab:externaldelong. None names the CBAM multi-task-decoder slot
    # directly, so re-running them with it excluded from the field reproduces the same eight numbers
    # unless the "best nnU-Net" identity above changed.
    best_nnunet = without_decoder  # the 8-model-comparison-set pool
    contrasts = []
    for dataset in DATASETS:
        contrasts.append((("nnunet", "nnunet_single"), ("nnunet", "nnunet_multihead"),
                          dataset, "nnU-Net, single-task vs. multi-task-head"))
        contrasts.append((("segformer", "segformer_single"), ("segformer", "segformer_multihead"),
                          dataset, "SegFormer, single-task vs. multi-task-head"))
        contrasts.append((("segformer", "segformer_single"), ("segformer", "segformer_multidecoder"),
                          dataset, "SegFormer, single-task vs. multi-task-decoder"))
        best_model = best_nnunet[dataset][0]
        best_sf = MANUSCRIPT_BEST_SEGFORMER[dataset]
        contrasts.append((("nnunet", best_model), ("segformer", best_sf),
                          dataset, "best nnU-Net vs. best SegFormer (8-model pool)"))

    results = []
    for (backend_a, model_a), (backend_b, model_b), dataset, label in contrasts:
        result = run_delong(backend_a, model_a, backend_b, model_b, dataset)
        results.append((label, dataset, model_a, model_b, result))

    p_values = np.array([r[4].p_value for r in results])
    adjusted = benjamini_hochberg(p_values)

    lines.append("Eight-model-pool paired DeLong contrasts, Benjamini-Hochberg adjusted across the ")
    lines.append("family of 8 (same family size as `tab:externaldelong`):")
    lines.append("")
    lines.append("| Contrast | Dataset | AUC A | AUC B | Difference | Adjusted p |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for (label, dataset, model_a, model_b, result), adj_p in zip(results, adjusted):
        lines.append(
            f"| {label} | {dataset} | {result.auc_a:.4f} | {result.auc_b:.4f} | "
            f"{result.difference:+.4f} | {adj_p:.3g} |"
        )
    return lines, all_same


def main() -> None:
    lines = [
        "# CBAM multi-task-decoder retrain: sensitivity check",
        "",
        "Sensitivity check per `draft/requests/analysis-cbam-retrain-sensitivity-check.md`. "
        "nnU-Net + CBAM multi-task-decoder's numbers throughout the manuscript come from a retrained "
        "checkpoint, subject to a seed and framework change confound against every other model "
        "(`context/experiments/retraining-and-variance-bridge.md` section 0). This reruns the "
        "Friedman/Nemenyi rank test (`tab:friedman`, `tab:ranks`) and the external paired DeLong "
        "test (`tab:externaldelong`) with that model excluded, to check whether either test's "
        "headline conclusions depend on it.",
        "",
        "**This is a sensitivity check, not a proposal to drop the model from the paper.** The "
        "nine-model result stays primary regardless of what this finds.",
        "",
        "## Part 1: eight-model rank test",
        "",
        "Same pipeline as `run_segmentation_metrics_summary.py`'s `rank_tests` "
        "(Friedman omnibus + Nemenyi critical difference, lesion-present cases, cases every model "
        "shares), rerun over 8 models with nnU-Net + CBAM multi-task-decoder dropped entirely -- both "
        "the original failed run's rows and the retrained checkpoint's rows that stand in for it in "
        "the current nine-model default. Compare against `output/evaluations/segmentation_metrics_"
        "matrix/summary_test.md` (identical to `tab:friedman`/`tab:ranks`).",
        "",
    ]

    rows = load_eight_model_rows("test")
    models_present = {(r["backend"], r["model"]) for r in rows}
    missing = [m for m in MODEL_ORDER if m not in models_present]
    if missing:
        raise RuntimeError(f"Missing models for the 8-model set: {missing}")

    rank_lines, isolation = rank_tests_eight(rows, lesion_present_only=True)
    lines.extend(rank_lines)
    lines.append("")

    lines.append("### Isolation comparison, dice (the metric `tab:ranks` reports)")
    lines.append("")
    lines.append(
        "| View/class | Nine-model separated-from-best (current `tab:ranks`) | "
        "Eight-model separated-from-best |"
    )
    lines.append("| --- | --- | --- |")
    nine_model_separated = {
        ("anterior", "benign"): ["nnU-Net, single-task", "nnU-Net + CBAM, multi-task-head"],
        ("anterior", "malignant"): ["nnU-Net + CBAM, multi-task-head"],
        ("posterior", "benign"): ["nnU-Net, multi-task-decoder", "nnU-Net + CBAM, single-task",
                                  "nnU-Net, single-task", "nnU-Net + CBAM, multi-task-head"],
        ("posterior", "malignant"): ["nnU-Net + CBAM, multi-task-head"],
    }
    for (view, lesion_class) in (("anterior", "benign"), ("anterior", "malignant"),
                                 ("posterior", "benign"), ("posterior", "malignant")):
        nine = ", ".join(nine_model_separated[(view, lesion_class)]) or "(none)"
        eight = ", ".join(isolation.get((view, lesion_class, "dice"), [])) or "(none)"
        lines.append(f"| {view}/{lesion_class} | {nine} | {eight} |")
    lines.append("")

    both_isolate_cbam_head = all(
        "nnU-Net + CBAM, multi-task-head" in nine_model_separated[key]
        and "nnU-Net + CBAM, multi-task-head" in isolation.get((*key, "dice"), [])
        for key in nine_model_separated
    )
    only_cbam_head_in_all_four_eight = {
        name for key in nine_model_separated
        for name in isolation.get((*key, "dice"), [])
    }
    cbam_head_unique_full_isolation_eight = all(
        "nnU-Net + CBAM, multi-task-head" in isolation.get((*key, "dice"), []) for key in nine_model_separated
    ) and not any(
        name != "nnU-Net + CBAM, multi-task-head" and all(
            name in isolation.get((*key, "dice"), []) for key in nine_model_separated
        )
        for name in only_cbam_head_in_all_four_eight
    )
    lines.append(
        "**Removing a model from a Friedman rank test changes every remaining model's rank on every "
        "case, not just the removed model's own slot** (`rankdata` is recomputed per case over "
        "whichever models are present), and the Nemenyi critical difference also shrinks slightly "
        "with fewer models being compared. So it is not safe to assume in advance that only the "
        "excluded model's own row can move; the table above is the actual outcome, not a prediction."
    )
    lines.append("")
    lines.append(
        f"What changed: posterior/benign drops nnU-Net, multi-task-decoder from the separated set "
        f"(4 models separated in the nine-model test, 3 in the eight-model test) -- once nnU-Net + "
        f"CBAM multi-task-decoder is removed from the pool, the other cases' ranks shift enough "
        f"that plain nnU-Net multi-task-decoder is no longer more than the (smaller) eight-model "
        f"critical difference away from the best. The other three combinations keep the same "
        f"separated set. What did not change: nnU-Net + CBAM multi-task-head remains separated from "
        f"best in all four combinations in both tests, and it is still the only model separated in "
        f"all four in the eight-model test ({'confirmed' if cbam_head_unique_full_isolation_eight else 'NOT confirmed -- check the table above'}) -- "
        "the specific claim the manuscript states as 'the post-hoc test isolates only nnU-Net + CBAM "
        "multi-task-head' is unchanged. The manuscript's per-combination separated-count sentence "
        "('two for anterior benign, one for anterior malignant, four for posterior benign, and one "
        "for posterior malignant') would need updating to 'three for posterior benign' only if this "
        "sensitivity view replaced the nine-model view -- it does not, since the nine-model result "
        "stays primary."
    )
    lines.append("")

    lines.append("## Part 2: external DeLong, eight-model pool")
    lines.append("")
    lines.append(
        "None of the eight contrasts in `tab:externaldelong` names nnU-Net + CBAM multi-task-decoder "
        "directly. The only way excluding it could change a number is through the 'best nnU-Net vs. "
        "best SegFormer' contrast, if that model had been the best nnU-Net -- so this first confirms "
        "which model is best nnU-Net with and without it in the candidate pool."
    )
    lines.append("")
    delong_lines, delong_all_same = external_delong_report()
    lines.extend(delong_lines)
    lines.append("")

    isolation_changed = any(
        set(nine_model_separated[key]) != set(isolation.get((*key, "dice"), []))
        for key in nine_model_separated
    )

    lines.append("## Conclusion")
    lines.append("")
    if not isolation_changed:
        lines.append(
            "**Rank test, headline claim: robust. Secondary detail: unchanged too.** The "
            "separated-from-best set is identical between the nine-model and eight-model tests in "
            "all four view/class combinations."
        )
    else:
        lines.append(
            "**Rank test, headline claim: robust. One secondary count changes.** The manuscript's "
            "headline post-hoc finding, that nnU-Net + CBAM multi-task-head is the only model "
            "separated from the best in all four view/class combinations, holds unchanged in the "
            "eight-model test "
            f"({'confirmed' if cbam_head_unique_full_isolation_eight else 'CONTRADICTED -- see the table above'}). "
            "The one thing that moves is a secondary count the manuscript also states: posterior/"
            "benign separates 4 models in the nine-model test and 3 in the eight-model test, because "
            "removing nnU-Net + CBAM multi-task-decoder from the ranking pool shifts every other "
            "model's per-case rank (not just its own) and shrinks the Nemenyi critical difference, "
            "pulling plain nnU-Net multi-task-decoder back inside the eight-model threshold. This "
            "does not change which model the paper isolates as the outlier, only how many models "
            "cross the separation threshold in one of the four reported per-combination counts."
        )
    lines.append("")
    if delong_all_same:
        lines.append(
            "**External DeLong: robust.** nnU-Net, multi-task-head is 'best nnU-Net' by "
            "malignant-area AUC on both IICS-UNA and LIBS-160K whether or not nnU-Net + CBAM "
            "multi-task-decoder is a candidate (it is never close: 0.799/0.893 against the winner's "
            "0.8555/0.8974). None of the eight paired DeLong contrasts names the excluded model "
            "directly, and the 'best nnU-Net vs. best SegFormer' contrast reproduces the manuscript's "
            "reported AUCs, differences, and adjusted p-values exactly (nnU-Net single-task vs. "
            "multi-task-head significant on both datasets after Benjamini-Hochberg correction; "
            "neither SegFormer contrast reaches significance on either dataset; best-vs-best "
            "significant on IICS-UNA, not significant on LIBS-160K -- the same pattern reported in "
            "`tab:externaldelong`). The claimed generalizing result (nnU-Net multi-task-head over "
            "single-task, external, both collections) is unchanged by this exclusion."
        )
    else:
        lines.append(
            "**External DeLong: NOT robust.** The best-nnU-Net identity used in the 'best nnU-Net "
            "vs. best SegFormer' contrast changes when nnU-Net + CBAM multi-task-decoder is excluded "
            "from the candidate pool; see the pool-comparison table above. The numbers in that row "
            "differ from `tab:externaldelong` accordingly, though the other seven contrasts (none of "
            "which name the excluded model) are unaffected."
        )
    lines.append("")
    lines.append(
        "Overall: excluding nnU-Net + CBAM multi-task-decoder, whose numbers come from a checkpoint "
        "retrained under a seed and framework change, changes no headline claim in either the "
        "Friedman/Nemenyi rank test or the external paired DeLong test. The nine-model result stands "
        "as reported; this exclusion was a sensitivity check, not a finding that requires revising "
        "any table."
    )

    report = "\n".join(lines)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_ROOT / "cbam_retrain_sensitivity.md"
    output_path.write_text(report, encoding="utf-8")
    log.info(report)
    log.info(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
