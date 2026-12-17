"""Evaluate one trained run on the validation part, the out-of-fold test part and the hold-out of its fold.

    uv run --project repositories/experiments python repositories/experiments/code/cv_runs/evaluate_run.py --model mauf_net --fold 0 --seed 42 [--limit 6] [--tag smoke]

One full-image forward per case (spec `inference`), region records for both lesion classes, MetaSeg fitted and the 95% removal threshold set on the
validation part of the same fold, then the metrics of spec `metrics` on the out-of-fold test part and on the hold-out. Writes only
<run_root>/uq/<run>/ (region records), <run_root>/runs/<run>/ (units_*.csv, skeleton_*.csv, summary.json). Reads the checkpoint of the run, never the
test part before the model and the filter are fixed (the filter and checkpoint come from validation only).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_common import load_spec, nnunet_environment, path_of, run_id, trainer_dir_name, use_fork_on_path  # noqa: E402

SPLITS = {"val": "val", "test": "fold_test", "holdout": "holdout"}  # records split name -> role in the fold table
# Views, classes, FROC levels, seeds and the checkpoint file come from the spec (data, inference, selection); only the record-split names are fixed here.


def case_lists(spec: dict, fold: int, limit: int | None) -> dict[str, list[str]]:
    table = json.loads(path_of(spec, "fold_table").read_text(encoding="utf-8"))
    entry = table["folds"][fold]
    lists = {"val": entry["val"], "test": entry["test"], "holdout": table["holdout"]}
    return {name: ids[:limit] for name, ids in lists.items()}


def case_tuples(raw: Path, ids: list[str]):
    return [(c, raw / "imagesTr" / f"{c}_0000.png", raw / "imagesTr" / f"{c}_0001.png",
             raw / "labelsTr" / "lesion" / f"{c}_0000.png", raw / "labelsTr" / "lesion" / f"{c}_0001.png") for c in ids]


def make_resolver(wbbs_spec, repository: Path):
    from wbbs_lguq.integrations.backend import ResolvedLesionModel
    from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter, load_wbbs_nnunet_model, prepare_wbbs_pair
    from PIL import Image

    def grayscale(path):
        with Image.open(path) as image:
            return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())

    def resolve(backend, model_name, view, lesion_target, device):
        model = load_wbbs_nnunet_model(wbbs_spec, repository_root=repository, device=device).eval()
        adapter = WBBSLesionAdapter(model, view=view, lesion_target=lesion_target)

        def prepare(anterior_path, posterior_path):
            prepared = prepare_wbbs_pair(grayscale(anterior_path), grayscale(posterior_path)).to(device)
            adapter.crop_hw = prepared.original_hw
            return prepared.image

        return ResolvedLesionModel(backend="nnunet", model=model, adapter=adapter, prepare=prepare)

    return resolve


def write_records(root: Path, name: str, split: str, grouped: dict) -> None:
    for (view, target), records in grouped.items():
        folder = root / name / "methods" / split / view / target
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def lesion_metrics(uq, compute, false_positives, fitted, uq_root: Path, name: str, filtering: dict, inference: dict) -> tuple[list[dict], dict]:
    """Per-unit Dice without and with MetaSeg removal, region AUC, false positives and lesion sensitivity."""
    target, joint, quantile = inference["scored_target"], filtering["joint_targets"], filtering["quantile"]
    views, levels = inference["views"], inference["froc_levels"]
    rows, aucs = [], []
    for view in views:
        try:
            decisions = uq.view_decisions(fitted, uq_root, name, view, target, joint, [filtering["method"]], quantile)
        except (ValueError, IndexError) as error:  # e.g. no false-positive or no true-positive region on the validation part
            return [], {"error": f"filter could not be fitted: {error}"}
        for unit in decisions:
            kept_area = sum(a for a, k in zip(unit.areas, unit.keep[filtering["method"]]) if k)
            kept_overlap = sum(o for o, k in zip(unit.overlaps, unit.keep[filtering["method"]]) if k)
            rows.append({"case": unit.case_id, "view": view, "truth_pixels": unit.ground_truth_pixels,
                         "dice_no_uq": compute.unit_dice(sum(unit.areas), sum(unit.overlaps), unit.ground_truth_pixels),
                         "dice_metaseg": compute.unit_dice(kept_area, kept_overlap, unit.ground_truth_pixels)})
        scores = [s for unit in decisions for s in unit.scores[filtering["method"]]]
        flags = [f for unit in decisions for f in unit.is_true_positive]
        aucs.append(uq.region_auc(scores, flags) if any(flags) and not all(flags) else float("nan"))
    result = false_positives.model_false_positives(fitted, uq_root, name, views, target, joint, [filtering["method"]],
                                                   quantile, levels, inference["froc_random_draws"], inference["froc_seed"])
    method = result["methods"][filtering["method"]]
    bearing = [r for r in rows if r["truth_pixels"] > 0]
    summary = {
        "units": len(rows), "units_with_malignant": len(bearing),
        "dice_no_uq": float(np.mean([r["dice_no_uq"] for r in bearing])),
        "dice_metaseg": float(np.mean([r["dice_metaseg"] for r in bearing if r["dice_metaseg"] is not None])),
        "region_auc_metaseg": float(np.nanmean(aucs)),
        "fp_per_case_no_uq": result["no_uq"]["fp_per_case"], "fp_per_case_metaseg": method["fp_per_case"],
        "lesion_sensitivity_no_uq": result["no_uq"]["sensitivity"], "lesion_sensitivity_metaseg": method["sensitivity"],
        "truth_lesions": result["truth_lesions"],
    } | {f"sensitivity_at_{level}_fp_metaseg": method["at_levels"][level] for level in levels}
    return rows, summary


def manual_views(patient_folds: Path) -> set[tuple[str, str]]:
    """Return (case_id, view) pairs marked 'manual' in datasets/folds/patient_folds.csv."""
    allowed: set[tuple[str, str]] = set()
    with patient_folds.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            case_id = row["case_id"]
            for view in ("anterior", "posterior"):
                flag = row[f"skeleton_{view}"]
                if flag not in ("manual", "ignore"):
                    raise ValueError(f"Unexpected skeleton_{view} flag for {case_id}: {flag!r}")
                if flag == "manual":
                    allowed.add((case_id, view))
    return allowed


def skeleton_dice(wbbs_spec, repository: Path, raw: Path, ids: list[str], manual: set, device, views, bone_classes: int, bone_regions: int) -> list[dict]:
    """Dice of the skeleton regions per manually labelled view, from the same full-image pass (mean over regions present in the label)."""
    from PIL import Image
    from wbbs_lguq.integrations.nnunet_wbbs import load_wbbs_nnunet_model, prepare_wbbs_pair

    model = load_wbbs_nnunet_model(wbbs_spec, repository_root=repository, device=device).eval()
    rows = []
    for case in ids:
        labelled = [v for v in views if (case, v) in manual]
        if not labelled:
            continue
        images = [torch.from_numpy(np.asarray(Image.open(raw / "imagesTr" / f"{case}_000{i}.png"), dtype=np.float32).copy()) for i in range(len(views))]
        pair = prepare_wbbs_pair(*images)
        with torch.no_grad():
            logits = model(pair.image.to(device))["bone"][0]
        h, w = pair.original_hw
        maps = {view: logits[i * bone_classes:(i + 1) * bone_classes, :h, :w] for i, view in enumerate(views)}
        for view in labelled:
            truth = np.asarray(Image.open(raw / "labelsTr" / "bone" / f"{case}_000{views.index(view)}.png"))
            predicted = maps[view].argmax(0).cpu().numpy()
            values = []
            for label in range(1, bone_regions + 1):
                t = truth == label
                if t.any():
                    values.append(2 * np.logical_and(predicted == label, t).sum() / ((predicted == label).sum() + t.sum()))
            rows.append({"case": case, "view": view, "skeleton_dice": float(np.mean(values))})
    del model
    return rows


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--limit", type=int, help="first N cases of each part, for a smoke test")
    parser.add_argument("--checkpoint", default=None, help="file name in the fold folder (default: the spec selection rule)")
    parser.add_argument("--results-root", type=Path, help="evaluate checkpoints of another results root (a check on earlier runs)")
    args = parser.parse_args()
    spec = load_spec(args.tag)
    os.environ.update(nnunet_environment(spec, args.seed))
    use_fork_on_path(spec)
    from filtered_dice import compute, false_positives
    from sample_figures import uq
    from wbbs_lguq.evaluation.scoring_run import score_split
    from wbbs_lguq.integrations.nnunet_wbbs import WBBSModelSpec

    model_spec = spec["models"][args.model]
    name = run_id(args.model, args.fold, args.seed)
    run_root = path_of(spec, "run_root")
    out_dir, uq_root = run_root / "runs" / name, run_root / "uq"
    results_root = args.results_root or path_of(spec, "results_root", args.seed)
    inference, data = spec["inference"], spec["data"]
    alias = inference["registry_alias_by_topology"][model_spec["topology"]]
    wbbs_spec = WBBSModelSpec(name=name, topology=model_spec["topology"], uses_cbam=model_spec["uses_cbam"],
                              dataset_name=model_spec["dataset_name"], trainer_name=trainer_dir_name(spec, model_spec),
                              results_root=results_root, fold=args.fold,
                              checkpoint_file=args.checkpoint or spec["selection"]["checkpoint_file"])
    raw = path_of(spec, "nnunet_raw") / data["raw_dataset_for_evaluation"]
    repository = path_of(spec, "nnunet_repo")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lists = case_lists(spec, args.fold, args.limit)
    resolver = make_resolver(wbbs_spec, repository)

    started = time.time()
    for split, ids in lists.items():
        grouped = score_split(backend="nnunet", model_name=alias, split=split, views=inference["views"], lesion_targets=inference["targets"],
                              device=device, with_lguq=inference["with_lguq"], tta_samples=inference["tta_samples"],
                              cases=case_tuples(raw, ids), resolve=resolver)
        write_records(uq_root, name, split, grouped)
        if split == "holdout":  # the hold-out is "test" of a sibling record folder that shares the validation records
            write_records(uq_root, f"{name}__holdout", "test", grouped)
        print(f"{name}: {split} {len(ids)} cases scored, {time.time() - started:.0f} s", flush=True)
    for view_target in uq_root.joinpath(name, "methods", "val").glob("*/*"):
        target_dir = uq_root / f"{name}__holdout" / "methods" / "val" / view_target.parent.name / view_target.name
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "records.jsonl").write_bytes((view_target / "records.jsonl").read_bytes())

    fitted = uq.load_fitted_scores(path_of(spec, "fitted_scores_module"))
    filtering = spec["filtering"]
    summary = {"run": name, "model": args.model, "fold": args.fold, "seed": args.seed, "checkpoint": wbbs_spec.checkpoint_file,
               "limit": args.limit, "cases": {k: len(v) for k, v in lists.items()}}
    manual = manual_views(path_of(spec, "patient_folds"))
    for split, record_name in (("fold_test", name), ("holdout", f"{name}__holdout")):
        rows, metrics = lesion_metrics(uq, compute, false_positives, fitted, uq_root, record_name, filtering, inference)
        if "error" in metrics and args.limit is None:
            raise RuntimeError(f"{name} {split}: {metrics['error']}")
        save_csv(out_dir / f"units_{split}.csv", rows)
        summary[split] = metrics
        if model_spec["skeleton"]:
            ids = lists["test" if split == "fold_test" else "holdout"]
            skeleton = skeleton_dice(wbbs_spec, repository, raw, ids, manual, device, inference["views"], data["bone_classes"], data["bone_regions"])
            save_csv(out_dir / f"skeleton_{split}.csv", skeleton)
            summary[split]["skeleton_dice_manual"] = float(np.mean([r["skeleton_dice"] for r in skeleton])) if skeleton else None
    summary["seconds"] = round(time.time() - started)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
