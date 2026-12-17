"""Metastasis classification on the three external datasets, from the segmentation models.

The trained models segment lesions; these datasets carry a per-view label of "bone metastases" or
"normal". The bridge between them is a per-view score derived from the malignant channel, which is
then judged by ROC AUC. AUC is the primary metric on purpose: it needs no threshold, so no cut-off
has to be invented to report the headline number. A fixed operating point is also reported, and it is
taken from the BS-80K validation split rather than chosen on the external data, which would leak.

Three scores are recorded per view, all monotone readings of the same output:

- `malignant_area`, the number of pixels predicted malignant. Closest to how the label was assigned.
- `malignant_probability_max`, the single most confident pixel. Sensitive to one small hot spot.
- `malignant_probability_sum`, the soft area. Between the other two.

Run in two stages because no single environment holds both backends: `--stage score` in whichever
environment suits the backend, `--stage evaluate` afterwards with no GPU.

Two limits on what these numbers can support, both structural rather than fixable here.

**SynthWBS1K has no posterior view.** The models take a two-channel anterior/posterior input. With
`--allow-duplicated-view` the anterior is copied into the posterior channel, which is an input the
models never saw in training. Those results are reported separately and must never be pooled with the
other two datasets. It also carries a third class, cardiac amyloidosis, absent from training; those
250 cases are excluded from the binary AUC and counted on their own.

**LIBS160K labels disagree between views on 782 cases.** That is why everything here is per view: a
deposit seen from behind need not be seen from the front, and collapsing to a case label would either
invent positives or discard them.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from wbbs_lguq.paths import EVALUATIONS, EXTERNAL_DATASETS, NNUNET_RAW, SEGFORMER_REPO, WORKSPACE
from wbbs_lguq import runlog

log = runlog.configure(__file__)


EXTERNAL_ROOT = EXTERNAL_DATASETS
NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset261_BS80KLesionOnly"
OUTPUT_ROOT = EVALUATIONS / "external_classification"

BENIGN, MALIGNANT = 1, 2
DATASETS = ("iicsuna582", "libs160k", "synthwbs1k")
SCORES = ("malignant_area", "malignant_probability_max", "malignant_probability_sum",
          "benign_area", "benign_probability_sum", "any_lesion_area")
# The score an operating point is derived for. Others are reported by AUC only.
PRIMARY_SCORE = "malignant_area"

# BS-80K validation split, used to pick the cut-off. Choosing it on the external data would leak.
VALIDATION_SPLIT = "val"
GROUND_TRUTH_LESION = NNUNET_RAW / GROUND_TRUTH_DATASET / "labelsTr" / "lesion"


def manifest(dataset: str) -> list[dict]:
    rows = list(csv.DictReader((EXTERNAL_ROOT / dataset / "manifest.csv").open(encoding="utf-8")))
    return [r for r in rows if r["overlaps_bs80k"] != "1"]


def exported_view(dataset: str, case_id: str, view: str) -> Path:
    return EXTERNAL_ROOT / dataset / "images" / case_id / f"{view}.png"


def segformer_prepare_factory(model_name: str, device):
    """A SegFormer input builder that can read the 16-bit dataset.

    The repository loader cannot. `load_image_tensor` calls `Image.open(path).convert("RGB")` and
    then divides by 255, and on a mode `I;16` file the conversion clips rather than rescales: 32.95
    percent of the pixels in the first IICSUNA582 view land on the ceiling.

    Scale is not free here the way it is for nnU-Net. nnU-Net z-scores each view, so any affine
    change washes out; SegFormer applies a fixed mean and standard deviation, so the absolute level
    of the input matters. The mapping used is the one already implicit in the 8-bit path: divide by
    the largest value the container can hold. For 8-bit that is 255, for 16-bit it is 65535. That is
    a property of the file format rather than a tuned number, and it lands IICSUNA582's mean at
    0.0128 against BS-80K's 0.015, so the two sit in the same range without anything being fitted.

    Everything else follows the repository loader exactly: bilinear resize to the configured view
    size, replicate to three channels, normalise, concatenate the two views along width.
    """
    import torch
    from PIL import Image

    sys.path.insert(0, str(SEGFORMER_REPO))
    from src.configs import ConfigHandler
    from src.datasets import normalize_image_tensor

    from wbbs_lguq.integrations.segformer_wbbs import get_segformer_model_spec

    config = ConfigHandler.from_json(get_segformer_model_spec(model_name).config_path)
    height, width = tuple(config.data.image_size)
    view_size = (height, width // 2)

    def read(path: Path) -> "torch.Tensor":
        with Image.open(path) as image:
            ceiling = 65535.0 if image.mode == "I;16" else 255.0
            array = np.asarray(image, dtype=np.float32)
        tensor = torch.from_numpy(array / ceiling)[None, None]
        tensor = torch.nn.functional.interpolate(
            tensor, size=view_size, mode="bilinear", align_corners=False)[0]
        return normalize_image_tensor(tensor.repeat(3, 1, 1).contiguous(),
                                      config.data.normalize_mean, config.data.normalize_std)

    def prepare(anterior_path: Path, posterior_path: Path):
        pair = torch.cat((read(anterior_path), read(posterior_path)), dim=2)
        return pair.unsqueeze(0).to(device)

    return prepare


def score_views(backend: str, model_name: str, datasets: tuple[str, ...], limit: int | None,
                allow_duplicated_view: bool) -> list[dict]:
    import torch

    from wbbs_lguq.integrations.backend import resolve_lesion_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"{backend}/{model_name} on {device}")

    resolved = {
        view: resolve_lesion_model(backend, model_name, view=view, lesion_target="malignant",
                                   device=device)
        for view in ("anterior", "posterior")
    }
    prepare = {view: entry.prepare for view, entry in resolved.items()}
    if backend == "segformer":
        # The repository loader clips 16-bit input; see segformer_prepare_factory.
        replacement = segformer_prepare_factory(model_name, device)
        prepare = {view: replacement for view in prepare}

    records = []
    for dataset in datasets:
        rows = manifest(dataset)
        if limit:
            rows = rows[:limit]
        skipped = 0
        for index, row in enumerate(rows):
            if index % 500 == 0:
                log.info(f"  {dataset} {index}/{len(rows)}")
            view = row["view"]
            anterior = exported_view(dataset, row["case_id"], "anterior")
            posterior = exported_view(dataset, row["case_id"], "posterior")
            if not posterior.exists():
                if not allow_duplicated_view:
                    skipped += 1
                    continue
                posterior = anterior          # flagged in the record, never pooled downstream
            prepared = prepare[view](anterior, posterior)
            with torch.no_grad():
                adapter = resolved[view].adapter
                probabilities = adapter.probabilities(adapter.forward(prepared))
            malignant = probabilities[0, MALIGNANT]
            benign = probabilities[0, BENIGN]
            predicted = probabilities.argmax(dim=1)[0]
            # The benign and any-lesion columns exist to test whether the malignant channel
            # specifically carries the signal, or whether predicting any lesion at all would do just
            # as well. The external label is metastasis against normal, so a benign-channel score
            # that discriminates equally would mean the models are detecting lesions rather than
            # grading them.
            records.append({
                "backend": backend,
                "model": model_name,
                "dataset": dataset,
                "case_id": row["case_id"],
                "view": view,
                "label": row["label"],
                "positive": int(row["positive"]),
                "label_seen_in_training": int(row["label_seen_in_training"]),
                "duplicated_view": int(not row["paired"] == "1"),
                "malignant_area": int((predicted == MALIGNANT).sum().item()),
                "malignant_probability_max": float(malignant.max().item()),
                "malignant_probability_sum": float(malignant.sum().item()),
                "benign_area": int((predicted == BENIGN).sum().item()),
                "benign_probability_sum": float(benign.sum().item()),
                "any_lesion_area": int((predicted > 0).sum().item()),
            })
        if skipped:
            log.info(f"  {dataset}: skipped {skipped} views with no posterior "
                  f"(pass --allow-duplicated-view to score them anyway)")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_ROOT / f"scores_{backend}_{model_name}.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    log.info(f"wrote {destination.relative_to(WORKSPACE)} ({len(records)} rows)")
    return records


def score_validation(backend: str, model_name: str) -> None:
    """Score the BS-80K validation views, so an operating point can be chosen without leaking.

    A cut-off picked on the external data would be fitted to the very thing it is then used to
    report, so the threshold comes from the validation split of the training dataset instead. That
    split is never used for any other number in this project.

    The label here is per view and derived from the reference mask: a view is positive when it
    contains at least one malignant pixel. That matches the external label, which marks a view as
    showing bone metastases.
    """
    import torch
    from PIL import Image

    from wbbs_lguq.integrations.backend import resolve_lesion_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_file = NNUNET_RAW / GROUND_TRUTH_DATASET / "split_seed42.csv"
    case_ids = [line.strip().split(",")[1]
                for line in split_file.read_text(encoding="utf-8").splitlines()[1:]
                if line.strip().split(",")[2] == VALIDATION_SPLIT]
    images = NNUNET_RAW / GROUND_TRUTH_DATASET / "imagesTr"
    log.info(f"{backend}/{model_name} on {len(case_ids)} validation cases")

    resolved = {v: resolve_lesion_model(backend, model_name, view=v, lesion_target="malignant",
                                        device=device) for v in ("anterior", "posterior")}
    records = []
    for index, case_id in enumerate(case_ids):
        if index % 100 == 0:
            log.info(f"  {index}/{len(case_ids)}")
        anterior, posterior = images / f"{case_id}_0000.png", images / f"{case_id}_0001.png"
        for view, suffix in (("anterior", "0000"), ("posterior", "0001")):
            truth = np.asarray(Image.open(GROUND_TRUTH_LESION / f"{case_id}_{suffix}.png"))
            prepared = resolved[view].prepare(anterior, posterior)
            with torch.no_grad():
                adapter = resolved[view].adapter
                probabilities = adapter.probabilities(adapter.forward(prepared))
            predicted = probabilities.argmax(dim=1)[0]
            records.append({
                "backend": backend, "model": model_name, "case_id": case_id, "view": view,
                "positive": int((truth == MALIGNANT).sum() > 0),
                "malignant_area": int((predicted == MALIGNANT).sum().item()),
                "benign_area": int((predicted == BENIGN).sum().item()),
                "any_lesion_area": int((predicted > 0).sum().item()),
            })

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_ROOT / f"validation_{backend}_{model_name}.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    log.info(f"wrote {destination.name} ({len(records)} rows, "
             f"{sum(r['positive'] for r in records)} positive)")


def youden_threshold(scores: np.ndarray, positive: np.ndarray) -> float:
    """Cut-off maximising sensitivity plus specificity minus one, over the observed score values.

    Youden's J is used rather than a fixed sensitivity target because no clinical operating point has
    been specified for this project. It is a property of the validation data, not a number chosen by
    hand, which is the whole point of deriving it here rather than on the external sets.
    """
    candidates = np.unique(scores)
    best_threshold, best_j = float(candidates[0]), -np.inf
    for threshold in candidates:
        flagged = scores >= threshold
        sensitivity = flagged[positive].mean() if positive.any() else 0.0
        specificity = (~flagged[~positive]).mean() if (~positive).any() else 0.0
        j = sensitivity + specificity - 1.0
        if j > best_j:
            best_threshold, best_j = float(threshold), j
    return best_threshold


def roc_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Rank-based AUC, ties averaged. Returns nan when one class is absent.

    Tie handling goes through `scipy.stats.rankdata` rather than a Python loop over the sorted
    scores. The loop was correct but ran once per bootstrap resample, which on the 6,982-view dataset
    meant about 14 million interpreted iterations per score per model. Ties are not an edge case
    here: `malignant_area` is an integer pixel count and one model produces the same value on every
    view of a dataset, so averaging them properly is required, not optional.
    """
    if positive.all() or not positive.any():
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(scores)
    n_positive = int(positive.sum())
    n_negative = len(scores) - n_positive
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
                 / (n_positive * n_negative))


def bootstrap_auc(scores: np.ndarray, positive: np.ndarray, resamples: int = 2000) -> tuple:
    generator = np.random.default_rng(42)
    values = []
    for _ in range(resamples):
        index = generator.integers(0, len(scores), len(scores))
        value = roc_auc(scores[index], positive[index])
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def evaluate() -> None:
    files = sorted(OUTPUT_ROOT.glob("scores_*.csv"))
    if not files:
        raise SystemExit(f"No score files in {OUTPUT_ROOT}. Run --stage score first.")

    rows = []
    for path in files:
        records = list(csv.DictReader(path.open(encoding="utf-8")))
        for dataset in sorted({r["dataset"] for r in records}):
            subset = [r for r in records if r["dataset"] == dataset]
            binary = [r for r in subset if r["label_seen_in_training"] == "1"]
            unseen = len(subset) - len(binary)
            duplicated = sum(1 for r in subset if r["duplicated_view"] == "1")
            positive = np.array([int(r["positive"]) for r in binary], dtype=bool)
            entry = {
                "backend": subset[0]["backend"], "model": subset[0]["model"], "dataset": dataset,
                "views": len(binary), "positive": int(positive.sum()),
                "unseen_class_views": unseen, "duplicated_view_views": duplicated,
            }
            for score_name in SCORES:
                if score_name not in binary[0]:
                    continue          # score files written before a column was added
                values = np.array([float(r[score_name]) for r in binary])
                auc = roc_auc(values, positive)
                low, high = bootstrap_auc(values, positive)
                entry[score_name] = auc
                entry[f"{score_name}_ci"] = f"[{low:.3f}, {high:.3f}]"

            # Operating point, if the validation scores for this model exist. The cut-off is taken
            # from the BS-80K validation split so it is not fitted to the data it is reported on.
            validation = OUTPUT_ROOT / f"validation_{entry['backend']}_{entry['model']}.csv"
            if validation.exists() and PRIMARY_SCORE in binary[0]:
                held = list(csv.DictReader(validation.open(encoding="utf-8")))
                threshold = youden_threshold(
                    np.array([float(r[PRIMARY_SCORE]) for r in held]),
                    np.array([int(r["positive"]) for r in held], dtype=bool),
                )
                flagged = np.array([float(r[PRIMARY_SCORE]) for r in binary]) >= threshold
                entry["threshold"] = threshold
                entry["sensitivity"] = float(flagged[positive].mean()) if positive.any() else float("nan")
                entry["specificity"] = float((~flagged[~positive]).mean()) if (~positive).any() else float("nan")
            rows.append(entry)

    lines = [
        "# Metastasis classification on external datasets",
        "",
        "Per view, not per case: the labels are per view and 782 LIBS160K cases disagree between "
        "their two views. AUC needs no threshold, so no cut-off is invented to report it. "
        "Intervals are 2.5th to 97.5th percentile over 2000 bootstrap resamples of the views.",
        "",
        "SynthWBS1K rows are not comparable to the other two. That dataset has no posterior view, so "
        "the anterior is duplicated into the posterior channel, which is an input no model saw in "
        "training. Its 250 cardiac amyloidosis views are excluded from the binary AUC and counted in "
        "their own column.",
        "",
        "| Backend | Model | Dataset | Views | Positive | AUC, area | AUC, max probability | "
        "AUC, summed probability | Unseen class | Duplicated view |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: (r["dataset"], r["backend"], r["model"])):
        lines.append(
            f"| {row['backend']} | {row['model']} | {row['dataset']} | {row['views']} | "
            f"{row['positive']} | {row['malignant_area']:.3f} {row['malignant_area_ci']} | "
            f"{row['malignant_probability_max']:.3f} {row['malignant_probability_max_ci']} | "
            f"{row['malignant_probability_sum']:.3f} {row['malignant_probability_sum_ci']} | "
            f"{row['unseen_class_views']} | {row['duplicated_view_views']} |"
        )

    if any("benign_area" in r for r in rows):
        lines += [
            "",
            "## Is it the malignant channel, or any lesion at all?",
            "",
            "The external label is metastasis against normal. If the benign channel discriminated "
            "just as well, the models would be detecting lesions rather than grading them, and the "
            "malignant AUC above would be describing something weaker than it appears to.",
            "",
            "| Backend | Model | Dataset | AUC, malignant | AUC, benign | AUC, any lesion |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
        for row in sorted(rows, key=lambda r: (r["dataset"], r["backend"], r["model"])):
            if "benign_area" not in row:
                continue
            lines.append(
                f"| {row['backend']} | {row['model']} | {row['dataset']} | "
                f"{row['malignant_area']:.3f} | {row['benign_area']:.3f} | "
                f"{row['any_lesion_area']:.3f} |"
            )

    if any("threshold" in r for r in rows):
        lines += [
            "",
            "## Operating point",
            "",
            f"Cut-off on `{PRIMARY_SCORE}`, chosen by Youden's J on the BS-80K validation split and "
            "then applied unchanged to the external data. Choosing it on the external data would fit "
            "it to the numbers it is used to report. Youden's J is used because no clinical operating "
            "point has been specified for this project; if one is, recompute against that target "
            "instead.",
            "",
            "| Backend | Model | Dataset | Threshold | Sensitivity | Specificity |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
        for row in sorted(rows, key=lambda r: (r["dataset"], r["backend"], r["model"])):
            if "threshold" not in row:
                continue
            lines.append(
                f"| {row['backend']} | {row['model']} | {row['dataset']} | "
                f"{row['threshold']:.0f} | {row['sensitivity']:.3f} | {row['specificity']:.3f} |"
            )

    report = "\n".join(lines)
    (OUTPUT_ROOT / "external_classification.md").write_text(report, encoding="utf-8")
    (OUTPUT_ROOT / "external_classification.json").write_text(json.dumps(rows, indent=2),
                                                              encoding="utf-8")
    log.info("\n" + report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("score", "score-validation", "evaluate"), required=True)
    parser.add_argument("--backend", choices=("nnunet", "segformer"))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--limit", type=int, help="Views per dataset, for a timing probe.")
    parser.add_argument("--allow-duplicated-view", action="store_true",
                        help="Score views whose case has no posterior by duplicating the anterior.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    if args.stage == "evaluate":
        evaluate()
        return
    if not args.backend or not args.models:
        parser.error(f"--stage {args.stage} needs --backend and --models")
    for model_name in args.models:
        if args.stage == "score-validation":
            score_validation(args.backend, model_name)
        else:
            score_views(args.backend, model_name, tuple(args.datasets), args.limit,
                        args.allow_duplicated_view)


if __name__ == "__main__":
    main()
