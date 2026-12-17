"""Whole-body abnormality classification AUC, one table row per model, one column per dataset.

Three of the four columns already exist: `output/evaluations/external_classification/
external_classification.json` carries `malignant_area` AUC per model for IICSUNA-582, LIBS-160K, and
SynthWBS-1K, LIBS-160K already filtered to `overlaps_bs80k != 1` at score time, so no further
deduplication is needed for that column. The fourth, BS-80K's own test split, was never scored: that
project's own script uses BS-80K only as the source of an operating-point threshold, never as a
reported AUC. This computes it the same way, `roc_auc` on `malignant_area` imported from that script
rather than reimplemented, so the number is comparable to the other three by construction.

`malignant_area`, the count of pixels predicted malignant, is the one score reported, matching
`PRIMARY_SCORE` in the source script.

A table replaces an earlier radar version of this figure: nine models across four datasets is 36
numbers, small enough that a plain table reads faster and more precisely than any chart, and it is
the conventional way papers report model x dataset AUC.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from wbbs_lguq import runlog
from wbbs_lguq.paths import EVALUATIONS, NNUNET_LESION_BONE_DATASET, WORKSPACE
from wbbs_lguq.registry import MODELS
from wbbs_lguq.viz.figure_style import MODEL_ORDER, model_style

log = runlog.configure(__file__)

EXTERNAL_ROOT = EVALUATIONS / "external_classification"
EXTERNAL_JSON = EXTERNAL_ROOT / "external_classification.json"
RAW_ROOT = EXTERNAL_ROOT / "bs80k_test_raw"      # per-model case-view scores, no scipy needed
CACHE = EXTERNAL_ROOT / "bs80k_test_classification.csv"     # reduced to AUC, needs scipy
TABLE_STEM = EXTERNAL_ROOT / "classification_auc_table"
GROUND_TRUTH_LESION = NNUNET_LESION_BONE_DATASET / "labelsTr" / "lesion"
IMAGES = NNUNET_LESION_BONE_DATASET / "imagesTr"

MALIGNANT = 2
DATASET_LABEL = {"bs80k": "BS-80K", "iicsuna582": "IICSUNA-582",
                 "libs160k": "LIBS-160K", "synthwbs1k": "SynthWBS-1K"}
DATASET_ORDER = ("bs80k", "iicsuna582", "libs160k", "synthwbs1k")


def _roc_auc():
    """`roc_auc` from the script that owns this metric, imported rather than reimplemented.

    Needs `scipy.stats.rankdata` internally. Only ever called from the reduction stage
    (`reduce_auc`), never from the scoring stage, so a scoring run in the SegFormer venv (which has
    no scipy) never touches this import.
    """
    scripts_data = Path(__file__).resolve().parents[1] / "data"
    if str(scripts_data) not in sys.path:
        sys.path.insert(0, str(scripts_data))
    from run_external_classification import roc_auc
    return roc_auc


def test_case_ids() -> list[str]:
    path = NNUNET_LESION_BONE_DATASET / "split_seed42.csv"
    return [line.split(",")[1] for line in path.read_text(encoding="utf-8").splitlines()[1:]
            if line.strip() and line.split(",")[2] == "test"]


def _raw_path(backend: str, model_name: str) -> Path:
    return RAW_ROOT / f"{backend}_{model_name}.csv"


def score_bs80k_test_raw(backend: str, model_name: str, device_name: str) -> None:
    """Run inference and write per-case-view (score, positive) rows. No scipy dependency: this is
    the half of the computation that must run under whichever venv the model itself needs."""
    import csv
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    import _retrained_a3_cbam  # noqa: F401  side effect: lets registry.py's renamed slot resolve

    import torch

    from wbbs_lguq.integrations.backend import resolve_lesion_model

    device = torch.device(device_name)
    resolved = {view: resolve_lesion_model(backend, model_name, view=view,
                                           lesion_target="malignant", device=device)
               for view in ("anterior", "posterior")}
    rows = []
    for case_id in test_case_ids():
        for view, suffix in (("anterior", "0000"), ("posterior", "0001")):
            from PIL import Image

            truth = np.asarray(Image.open(GROUND_TRUTH_LESION / f"{case_id}_{suffix}.png"))
            prepared = resolved[view].prepare(IMAGES / f"{case_id}_0000.png",
                                              IMAGES / f"{case_id}_0001.png")
            with torch.no_grad():
                probabilities = resolved[view].adapter.probabilities(
                    resolved[view].adapter.forward(prepared))
            predicted = probabilities.argmax(dim=1)[0]
            rows.append({"case_id": case_id, "view": view,
                        "score": int((predicted == MALIGNANT).sum().item()),
                        "positive": bool((truth == MALIGNANT).any())})
    del resolved
    if device.type == "cuda":
        torch.cuda.empty_cache()

    path = _raw_path(backend, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "view", "score", "positive"])
        writer.writeheader()
        writer.writerows(rows)


def score_all_raw(device_name: str, force: bool) -> None:
    """Scoring stage: write a raw score file per model. Safe to run repeatedly across venvs — each
    model is skipped once its raw file exists, so a SegFormer-venv run and an nnU-Net-venv run each
    only do the models they can, in either order."""
    for entry in MODELS:
        if _raw_path(entry.backend, entry.name).is_file() and not force:
            log.info(f"{entry.backend}/{entry.name}: raw scores already cached, skipping")
            continue
        log.info(f"{entry.backend}/{entry.name} on BS-80K test")
        score_bs80k_test_raw(entry.backend, entry.name, device_name)
        log.info(f"  wrote {_raw_path(entry.backend, entry.name).name}")


def reduce_auc(force: bool) -> dict[tuple[str, str], float]:
    """Reduction stage: raw per-case-view scores -> AUC. Needs scipy, so this only ever runs under
    the nnU-Net venv, against whatever raw files scoring has produced so far (from either venv)."""
    import csv

    roc_auc = _roc_auc()
    results: dict[tuple[str, str], float] = {}
    if CACHE.is_file() and not force:
        with CACHE.open(encoding="utf-8") as handle:
            results = {(r["backend"], r["model"]): float(r["auc"]) for r in csv.DictReader(handle)}

    for entry in MODELS:
        if (entry.backend, entry.name) in results and not force:
            continue
        raw_path = _raw_path(entry.backend, entry.name)
        if not raw_path.is_file():
            log.info(f"{entry.backend}/{entry.name}: no raw scores yet, skipping")
            continue
        with raw_path.open(encoding="utf-8") as handle:
            raw_rows = list(csv.DictReader(handle))
        scores = np.array([float(r["score"]) for r in raw_rows], dtype=np.float64)
        positive = np.array([r["positive"] == "True" for r in raw_rows], dtype=bool)
        results[(entry.backend, entry.name)] = roc_auc(scores, positive)
        log.info(f"{entry.backend}/{entry.name}: AUC={results[(entry.backend, entry.name)]:.4f}")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["backend", "model", "auc"])
        writer.writeheader()
        for (backend, model_name), auc in results.items():
            writer.writerow({"backend": backend, "model": model_name, "auc": auc})
    log.info(f"wrote {CACHE.name}")
    return results


def load_or_compute(device_name: str, force: bool) -> dict[tuple[str, str], float]:
    """(backend, model_name) -> BS-80K test AUC.

    Two independent stages: `score_all_raw` (no scipy, needs the model's own venv) writes raw
    per-case-view scores per model; `reduce_auc` (needs scipy) turns whatever raw files exist into
    AUCs. Splitting them means a SegFormer-venv run can complete its models' scoring even though it
    cannot import scipy to reduce them — the reduction happens later, under the nnU-Net venv, against
    the raw files every venv has contributed.
    """
    score_all_raw(device_name, force)
    results = reduce_auc(force)
    missing = [(e.backend, e.name) for e in MODELS if (e.backend, e.name) not in results]
    if missing:
        log.info(f"AUC still missing for {missing}; run score_all_raw under the venv(s) that own "
                 "those models, then re-run this script under the nnU-Net venv to reduce.")
    return results


def external_auc() -> dict[tuple[str, str, str], float]:
    """(backend, model_name, dataset) -> malignant_area AUC, from the existing evaluation."""
    if not EXTERNAL_JSON.is_file():
        raise SystemExit(f"{EXTERNAL_JSON} does not exist; run run_external_classification.py "
                         "--stage evaluate first.")
    rows = json.loads(EXTERNAL_JSON.read_text(encoding="utf-8"))
    return {(r["backend"], r["model"], r["dataset"]): r["malignant_area"] for r in rows
            if "malignant_area" in r}


def build_table(bs80k: dict[tuple[str, str], float],
                external: dict[tuple[str, str, str], float]) -> list[dict]:
    missing_bs80k = [(b, m) for b, m in MODEL_ORDER if (b, m) not in bs80k]
    if missing_bs80k:
        raise SystemExit(f"BS-80K test AUC missing for {missing_bs80k}; run score_all_raw under "
                         "the venv(s) that own those models, then reduce under the nnU-Net venv.")
    missing = [(b, m, d) for b, m in MODEL_ORDER for d in DATASET_ORDER[1:]
              if (b, m, d) not in external]
    if missing:
        raise SystemExit(f"External AUC missing for {missing}")

    rows = []
    for backend, model_name in MODEL_ORDER:
        row = {"model": model_style(backend, model_name).label}
        row["BS-80K"] = bs80k[(backend, model_name)]
        for dataset in DATASET_ORDER[1:]:
            row[DATASET_LABEL[dataset]] = external[(backend, model_name, dataset)]
        rows.append(row)
    return rows


def write_table(rows: list[dict]) -> list[Path]:
    import csv

    columns = ["model"] + [DATASET_LABEL[d] for d in DATASET_ORDER]
    TABLE_STEM.parent.mkdir(parents=True, exist_ok=True)

    csv_path = TABLE_STEM.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row["model"]] + [f"{row[c]:.4f}" for c in columns[1:]])

    md_path = TABLE_STEM.with_suffix(".md")
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join([row["model"]] + [f"{row[c]:.4f}" for c in columns[1:]])
                     + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return [csv_path, md_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--scores-only", action="store_true",
                        help="Run the scoring stage only, skip AUC reduction and the table write. "
                             "For environments without scipy, e.g. the SegFormer venv.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    import torch

    device_name = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    if args.scores_only:
        score_all_raw(device_name, args.force)
        return

    bs80k = load_or_compute(device_name, args.force)
    missing = [(e.backend, e.name) for e in MODELS if (e.backend, e.name) not in bs80k]
    if missing:
        log.info(f"BS-80K AUC incomplete, {missing}; skipping table write until every model has "
                 "raw scores and this has run under a scipy-enabled venv to reduce them.")
        return
    external = external_auc()
    rows = build_table(bs80k, external)
    for path in write_table(rows):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
