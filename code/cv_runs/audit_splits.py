"""Audit the BS-80K split behind the 14 trained configurations and test a five-fold proposal (read-only).

Run from the project root:

    uv run --no-project --with pandas --with numpy --with pillow --with tqdm --with scikit-learn python repositories/experiments/code/cv_runs/audit_splits.py

Checks: split sizes and ratios, one study per patient, case-level label prevalence per split, byte-identical images
across patients and splits, case-ID agreement across the manifest, the supplement assignment, the 14 metric files and
the 14 uncertainty records, and the nnU-Net/SegFormer training-log split sizes. It also builds a dry run of the
fixed 293-case hold-out plus a patient-level stratified five-fold split of the other cases. Nothing outside results/analyses/split_audit-261114/ is written.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from paths_bridge import load_paths, resolve_path  # noqa: E402

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "audit_splits.json"
ID_PATTERN = re.compile(r"^bs80k_\d{4}$")


def case_of(patient: str) -> str:
    return f"bs80k_{int(patient.split('_')[1]):04d}"


def load_manifest(cfg) -> pd.DataFrame:
    table = pd.read_csv(resolve_path(cfg["manifest"], PATHS))
    table["case"] = table.patient_id.map(case_of)
    return table


def case_table(manifest, cfg) -> pd.DataFrame:
    """One row per evaluated case with its split and the labels that decide stratification."""
    skeleton = manifest[manifest.mask_set == "skeleton_masks"]
    cases = skeleton[skeleton.split != "unused"]
    studies = cases.groupby("case").study_id.nunique()
    split = cases.groupby("case").split.nunique()
    views = cases.groupby("case").view.nunique()
    out = pd.DataFrame({"split": cases.groupby("case").split.first(), "studies": studies, "split_values": split, "views": views})
    manual = cases[cases.source == "manual"].groupby("case").size()
    out["manual_skeleton_views"] = manual.reindex(out.index).fillna(0).astype(int)
    hotspot = manifest[(manifest.mask_set == "hotspot_masks") & manifest.case.isin(out.index)]
    benign, malignant = {}, {}
    with zipfile.ZipFile(ROOT / cfg["hotspot_zip"]) as archive:
        for row in tqdm(hotspot.itertuples(), total=len(hotspot), desc="hotspot masks", unit="mask"):
            values = np.unique(np.array(Image.open(io.BytesIO(archive.read(row.file)))))
            benign[row.case] = benign.get(row.case, False) or bool((values == 1).any())
            malignant[row.case] = malignant.get(row.case, False) or bool((values == 2).any())
    out["has_benign"] = pd.Series(benign).reindex(out.index).fillna(False).astype(bool)
    out["has_malignant"] = pd.Series(malignant).reindex(out.index).fillna(False).astype(bool)
    return out


def duplicate_images(manifest, cases, cfg) -> pd.DataFrame:
    """Identical raw image bytes under different patients, with the split of each."""
    root = ROOT / cfg["raw_dir"]
    digests = {}
    files = sorted(root.glob("patient_*/study_*/*.png"))
    for path in tqdm(files, desc="hash raw images", unit="img"):
        digests.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), []).append(
            (case_of(path.parts[-3]), path.stem)
        )
    rows = []
    for digest, members in digests.items():
        if len({case for case, _ in members}) > 1:
            for case, view in members:
                rows.append({"sha256": digest, "case": case, "view": view,
                             "split": cases.split.get(case, "not_evaluated")})
    return pd.DataFrame(rows)


def id_agreement(cases, cfg) -> pd.DataFrame:
    expected = {s: set(cases.index[cases.split == s]) for s in ("train", "validation", "test")}
    supplement = pd.read_csv(ROOT / cfg["supplement_assignment"]).set_index("case").split
    rows = [{"source": "supplement_assignment", "model": "-", "ids": int((supplement == "test").sum()),
             "equals_manifest_test": set(supplement.index[supplement == "test"]) == expected["test"],
             "bad_format": int((~supplement.index.to_series().str.match(ID_PATTERN)).sum())}]
    for model_dir in sorted((ROOT / cfg["metrics_dir"]).iterdir()):
        data = json.loads((model_dir / "test_metrics.json").read_text(encoding="utf-8"))
        ids = {r["case_id"] for r in data["tasks"]["lesion"]["per_case_view_label"]}
        rows.append({"source": "test_metrics.json", "model": model_dir.name, "ids": len(ids),
                     "equals_manifest_test": ids == expected["test"],
                     "bad_format": sum(not ID_PATTERN.match(i) for i in ids)})
    for model_dir in sorted((ROOT / cfg["uq_dir"]).iterdir()):
        for split, key in (("test", "test"), ("val", "validation")):
            ids = set()
            for path in (model_dir / "methods" / split).glob("*/*/records.jsonl"):
                with path.open(encoding="utf-8") as handle:
                    ids |= {json.loads(line)["case_id"] for line in handle}
            rows.append({"source": f"uq_records_{split}", "model": model_dir.name, "ids": len(ids),
                         "equals_manifest_test": ids == expected[key],
                         "bad_format": sum(not ID_PATTERN.match(i) for i in ids)})
    return pd.DataFrame(rows)


def log_split_sizes(cfg) -> pd.DataFrame:
    """Split sizes, epoch range and mean epoch time of every nnU-Net training log: the July logs and the
    training_log files beside the checkpoints (the retrains of 2026-08-29 to 09-10 that produced them)."""
    pattern = re.compile(r"This split has (\d+) training and (\d+) validation cases")
    epoch_time = re.compile(r"Epoch time: ([\d.]+) s")
    epoch_header = re.compile(r": Epoch\s+(\d+)\s*$", re.MULTILINE)
    paths = sorted((ROOT / cfg["training_logs_dir"]).glob("*.log"))
    paths += sorted((ROOT / cfg["weights_dir"]).rglob("training_log*.txt"))
    rows = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        epochs = [int(e) for e in epoch_header.findall(text)]
        times = [float(t) for t in epoch_time.findall(text)]
        run = path.parent.parent.name if path.suffix == ".txt" else "-"
        for train, validation in sorted(set(pattern.findall(text))):
            rows.append({"log": path.name, "run": run, "train": int(train), "validation": int(validation),
                         "first_epoch": min(epochs, default=None), "last_epoch": max(epochs, default=None),
                         "mean_epoch_seconds": round(float(np.mean(times)), 1) if times else None})
    return pd.DataFrame(rows)


def duplicate_groups(cases, duplicates) -> dict:
    group = {case: case for case in cases.index}
    for _, block in duplicates.groupby("sha256"):
        keep = block.case.iloc[0]
        for case in block.case:
            if case in group:
                group[case] = keep
    return group


def fold_proposal(cases, duplicates, cfg):
    """Fixed hold-out plus five folds. The 293 original test cases stay the hold-out of every model. The other
    cases (minus any case whose image is a copy of a hold-out case) form the pool: five patient-level folds,
    identical-image cases in one fold, and inside each fold a validation part of about 10% of the remaining
    cases drawn the same way. Returns the table, the nnU-Net splits_final.json entries (train and val only) and
    the held-out fold lists."""
    proposal = cfg["fold_proposal"]
    group = duplicate_groups(cases, duplicates)
    holdout = cases.index[cases.split == "test"]
    holdout_groups = {group[c] for c in holdout}
    dropped = [c for c in cases.index if cases.split[c] != "test" and group[c] in holdout_groups]
    pool = cases.drop(index=list(holdout) + dropped)
    groups = np.array([group[c] for c in pool.index])
    columns = proposal.get("stratify_by", ["has_malignant", "has_benign"])  # one stratum per combination of these case-level flags
    stratum = pool[columns].astype(int).dot(2 ** np.arange(len(columns))[::-1]).to_numpy()
    ids = np.array(pool.index)
    outer = StratifiedGroupKFold(n_splits=proposal["folds"], shuffle=True, random_state=proposal["seed"])
    fold = np.full(len(pool), -1)
    entries, held_out = [], []
    inner_splits = round(1 / proposal["validation_fraction"])
    for index, (rest, test_index) in enumerate(outer.split(ids, stratum, groups=groups)):
        fold[test_index] = index
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=proposal["seed"] + index)
        train_index, val_index = next(inner.split(ids[rest], stratum[rest], groups=groups[rest]))
        entries.append({"train": sorted(ids[rest][train_index]), "val": sorted(ids[rest][val_index])})
        held_out.append(sorted(ids[test_index]))
    assert (fold >= 0).all(), "a case has no fold"
    for _, block in pd.DataFrame({"group": groups, "fold": fold}).groupby("group"):
        assert block.fold.nunique() == 1, "identical images split across folds"
    for entry, test in zip(entries, held_out):
        parts = [set(entry["train"]), set(entry["val"]), set(test)]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), "roles overlap"
        assert sum(map(len, parts)) == len(pool), "roles do not cover the pool"
        assert not set(holdout) & set().union(*parts), "a hold-out case is in a fold"
        assert not holdout_groups & {group[c] for c in entry["train"] + entry["val"] + test}, "a hold-out copy is in a fold"
        held = {group[c] for c in test}
        assert not held & {group[c] for c in entry["train"] + entry["val"]}, "an identical image crosses the test fold"
    out = pool[["has_benign", "has_malignant", "manual_skeleton_views"]].copy()
    out["fold"] = fold
    out["original_split"] = pool.split
    return out, entries, held_out, list(holdout), dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    cfg = json.loads(parser.parse_args().config.read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(cfg)
    cases = case_table(manifest, cfg)
    sizes = cases.split.value_counts()
    expected = cfg["expected"]
    checks = {
        "cases": len(cases) == expected["cases"],
        "split sizes": all(sizes.get(k, 0) == expected[k] for k in ("train", "validation", "test")),
        "one study per case": bool((cases.studies == 1).all()),
        "one split per case": bool((cases.split_values == 1).all()),
        "both views per case": bool((cases.views == 2).all()),
        "id format": bool(cases.index.to_series().str.match(ID_PATTERN).all()),
    }
    prevalence = cases.groupby("split").agg(
        cases=("has_malignant", "size"), malignant_cases=("has_malignant", "sum"), benign_cases=("has_benign", "sum"),
        manual_skeleton_views=("manual_skeleton_views", "sum"))
    prevalence["ratio"] = (prevalence.cases / prevalence.cases.sum()).round(4)
    prevalence["malignant_share"] = (prevalence.malignant_cases / prevalence.cases).round(4)
    prevalence["benign_share"] = (prevalence.benign_cases / prevalence.cases).round(4)

    duplicates = duplicate_images(manifest, cases, cfg)
    ids = id_agreement(cases, cfg)
    logs = log_split_sizes(cfg)
    folds, entries, held_out, holdout, dropped = fold_proposal(cases, duplicates, cfg)
    (out_dir / "splits_final_dry_run.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
    (out_dir / "fold_test_and_holdout_dry_run.json").write_text(
        json.dumps({"holdout": sorted(holdout), "dropped_copies_of_holdout": dropped, "fold_test": held_out}, indent=1),
        encoding="utf-8")
    sizes_by_fold = pd.DataFrame([{"fold": i, "train": len(e["train"]), "val": len(e["val"]), "fold_test": len(t),
                                   "holdout": len(holdout), "val_malignant_cases": int(cases.has_malignant[e["val"]].sum())}
                                  for i, (e, t) in enumerate(zip(entries, held_out))])
    sizes_by_fold.to_csv(out_dir / "fold_role_sizes.csv", index=False)
    fold_table = folds.groupby("fold").agg(
        cases=("fold", "size"), malignant_cases=("has_malignant", "sum"), benign_cases=("has_benign", "sum"),
        manual_skeleton_views=("manual_skeleton_views", "sum"))
    original_in_fold = pd.crosstab(folds.fold, folds.original_split)

    prevalence.to_csv(out_dir / "prevalence_by_split.csv")
    duplicates.to_csv(out_dir / "duplicate_images.csv", index=False)
    ids.to_csv(out_dir / "id_agreement.csv", index=False)
    logs.to_csv(out_dir / "log_split_sizes.csv", index=False)
    folds.to_csv(out_dir / "fold_proposal_dry_run.csv")
    fold_table.to_csv(out_dir / "fold_proposal_balance.csv")

    print("checks:", checks)
    print("\nprevalence\n", prevalence.to_string())
    print("\nduplicate image groups across patients:", duplicates.sha256.nunique())
    print(duplicates.to_string(index=False) if len(duplicates) else "none")
    print("\nid agreement (False or bad_format>0 are findings)\n", ids.to_string(index=False))
    print("\ntraining-log split sizes\n", logs.to_string(index=False))
    print("\nfold proposal balance\n", fold_table.to_string())
    print("\noriginal split per proposed fold\n", original_in_fold.to_string())
    print("\nroles per fold\n", sizes_by_fold.to_string(index=False))
    print("dropped copies of hold-out cases:", dropped)


if __name__ == "__main__":
    main()
