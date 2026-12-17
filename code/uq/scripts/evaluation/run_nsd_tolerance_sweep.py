"""Normalized surface Dice tolerance sensitivity sweep.

`metrics/boundary.py` defaults NSD's tolerance to 2.0 px and its docstring says plainly that this is
a stated reporting choice, not a derived constant: no inter-rater study exists for these
pseudo-labels, so the tolerance cannot be calibrated from annotation variability. This script shows
whether that choice drives any conclusion, by recomputing NSD across a range of tolerances and
checking whether the model ranking moves.

The claim being tested is about *ordering*, not level. NSD rises monotonically with tolerance by
construction, so every model improves as the tolerance grows; that is arithmetic, not a finding. What
matters is whether the ranking of the nine models is stable, because the ranking is what a
conclusion would rest on. Spearman correlation against the 2.0 px ranking answers exactly that.

Runs on CPU by recomputing boundary distances from the stored predictions. To avoid a second full
inference pass, it recomputes only for the flagship view/class and a case subsample, both stated in
the output.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image


from wbbs_lguq.metrics.boundary import _symmetric_distances  # noqa: PLC2701 - reuse, do not duplicate
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)

MATRIX_ROOT = EVALUATIONS / "segmentation_metrics_matrix"
OUTPUT_ROOT = EVALUATIONS / "nsd_tolerance_sweep"
NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"

TOLERANCES = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
DEFAULT_TOLERANCE = 2.0

PROSE_NAMES = {
    ("nnunet", "nnunet_single"): "nnU-Net, single-task",
    ("nnunet", "nnunetcbam_single"): "nnU-Net + CBAM, single-task",
    ("nnunet", "nnunet_multihead"): "nnU-Net, multi-task-head",
    ("nnunet", "nnunetcbam_multihead"): "nnU-Net + CBAM, multi-task-head",
    ("nnunet", "nnunet_multidecoder"): "nnU-Net, multi-task-decoder",
    ("nnunet", "a3_dual_decoder_cbam"): "nnU-Net + CBAM, multi-task-decoder",
    ("segformer", "segformer_single"): "SegFormer, single-task",
    ("segformer", "segformer_multihead"): "SegFormer, multi-task-head",
    ("segformer", "segformer_multidecoder"): "SegFormer, multi-task-decoder",
}


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--view", default="posterior", choices=("anterior", "posterior"))
    parser.add_argument("--lesion-class", default="benign", choices=("benign", "malignant"))
    parser.add_argument("--max-cases", type=int, default=80,
                        help="Cases per model, sampled deterministically from the shared case list.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # The per-case CSVs record which cases each model had a defined boundary metric on, but not the
    # masks themselves, so predictions have to be recomputed. Reusing the CSV only to pick the
    # lesion-present cases keeps this to one pass over a subsample.
    rows_by_model: dict[tuple[str, str], list[str]] = defaultdict(list)
    for backend in ("nnunet", "segformer"):
        path = MATRIX_ROOT / f"per_case_{args.split}_{backend}.csv"
        if not path.is_file():
            log.info(f"missing {path.name}, skipping {backend}")
            continue
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["view"] != args.view or row["lesion_class"] != args.lesion_class:
                    continue
                if int(row["target_pixels"]) == 0 or int(row["predicted_pixels"]) == 0:
                    continue
                rows_by_model[(row["backend"], row["model"])].append(row["case_id"])

    if not rows_by_model:
        raise SystemExit(f"No per-case rows found under {MATRIX_ROOT}. Run the matrix script first.")

    shared_cases = sorted(set.intersection(*(set(v) for v in rows_by_model.values())))
    sampled = shared_cases[:: max(1, len(shared_cases) // args.max_cases)][: args.max_cases]
    log.info(f"{len(rows_by_model)} models, {len(shared_cases)} shared lesion-present cases, "
          f"{len(sampled)} sampled")

    from wbbs_lguq.integrations.backend import resolve_lesion_model

    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    suffix = "_0000" if args.view == "anterior" else "_0001"
    class_index = 1 if args.lesion_class == "benign" else 2
    device = torch.device("cpu")

    per_model_nsd: dict[tuple[str, str], dict[float, list[float]]] = {}
    for (backend, model_name) in sorted(rows_by_model, key=lambda k: list(PROSE_NAMES).index(k)):
        log.info(f"=== {PROSE_NAMES[(backend, model_name)]} ===")
        try:
            resolved = resolve_lesion_model(backend, model_name, view=args.view,
                                            lesion_target="malignant", device=device)
        except Exception as error:  # noqa: BLE001 - one backend may be unavailable in this venv
            log.info(f"  skipped: {type(error).__name__}: {error}")
            continue

        collected: dict[float, list[float]] = {t: [] for t in TOLERANCES}
        with torch.no_grad():
            for case_id in sampled:
                image = resolved.prepare(
                    dataset_root / "imagesTr" / f"{case_id}_0000.png",
                    dataset_root / "imagesTr" / f"{case_id}_0001.png",
                )
                predicted = resolved.adapter.probabilities(resolved.adapter.forward(image)).argmax(dim=1)[0]
                prediction_mask = (predicted == class_index).cpu()
                ground_truth = read_label(dataset_root / "labelsTr" / "lesion" / f"{case_id}{suffix}.png")
                target_mask = torch.from_numpy(ground_truth == class_index)

                distances = _symmetric_distances(prediction_mask, target_mask)
                if distances is None:
                    continue
                forward, backward = distances
                total = forward.size + backward.size
                for tolerance in TOLERANCES:
                    within = int((forward <= tolerance).sum() + (backward <= tolerance).sum())
                    collected[tolerance].append(within / total)

        per_model_nsd[(backend, model_name)] = collected
        log.info(f"  {len(collected[DEFAULT_TOLERANCE])} cases with a defined surface")
        del resolved

    if not per_model_nsd:
        raise SystemExit("No model produced boundary distances; nothing to report.")

    from scipy.stats import spearmanr

    models = list(per_model_nsd)
    means = {t: np.array([np.mean(per_model_nsd[m][t]) for m in models]) for t in TOLERANCES}
    reference_rank = (-means[DEFAULT_TOLERANCE]).argsort().argsort()

    lines = [
        "# Normalized surface Dice: tolerance sensitivity",
        "",
        f"{args.split} split, {args.view} view, {args.lesion_class} class, {len(sampled)} shared "
        f"lesion-present cases, {len(models)} models. CPU only.",
        "",
        "NSD rises with tolerance by construction, so rising values are arithmetic and not a result. "
        "The question is whether the *ranking* moves, since that is what a conclusion would rest on. "
        "Spearman is computed against the ranking at the reported default of "
        f"{DEFAULT_TOLERANCE} px.",
        "",
        "| Tolerance px | " + " | ".join(PROSE_NAMES[m] for m in models) + " | Spearman vs default |",
        "| ---: | " + " | ".join(["---:"] * len(models)) + " | ---: |",
    ]
    for tolerance in TOLERANCES:
        rank = (-means[tolerance]).argsort().argsort()
        rho = spearmanr(reference_rank, rank).statistic if len(models) > 2 else float("nan")
        marker = " (default)" if tolerance == DEFAULT_TOLERANCE else ""
        cells = " | ".join(f"{v:.4f}" for v in means[tolerance])
        lines.append(f"| {tolerance}{marker} | {cells} | {rho:.4f} |")

    rhos = []
    for tolerance in TOLERANCES:
        rank = (-means[tolerance]).argsort().argsort()
        if len(models) > 2:
            rhos.append(float(spearmanr(reference_rank, rank).statistic))
    lines.append("")
    if rhos and min(rhos) == 1.0:
        lines.append(
            f"**The ranking is identical at every tolerance from {min(TOLERANCES)} to "
            f"{max(TOLERANCES)} px** (Spearman 1.0 throughout). The {DEFAULT_TOLERANCE} px default "
            "does not drive any ordering conclusion drawn from NSD."
        )
    elif rhos:
        lines.append(
            f"**The ranking moves.** Spearman against the {DEFAULT_TOLERANCE} px ranking falls to "
            f"{min(rhos):.4f} at its worst. Any NSD-based ordering claim must state the tolerance and "
            "should be checked at more than one value."
        )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / f"nsd_tolerance_sweep_{args.split}_{args.view}_{args.lesion_class}.md").write_text(
        report, encoding="utf-8"
    )


if __name__ == "__main__":
    main()
