"""Build the five-fold cross-validation split for the multi-task-decoder experiment.

The single-fold partition that the six existing nnU-Net models were trained on is
the only record of how those models were split, so it is backed up before this
script writes anything. The five folds are drawn over exactly the union of that
partition's train and validation cases, which is what keeps the 293 held-out test
cases out of every fold.

A second plans file is written alongside the original with a new ``plans_name``.
nnU-Net builds its results directory from trainer, plans name, and configuration,
so the rename is what stops fold 0 of this experiment from overwriting the
already-trained multi-task-decoder model. ``data_identifier`` is deliberately left
alone: it points at the preprocessed tensors, which are reused as they are.

Run with ``--apply`` to write. Without it the script only reports what it would do.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from sklearn.model_selection import KFold

from wbbs_lguq.paths import EVALUATIONS, NNUNET_PREPROCESSED

DATASET = "Dataset260_BS80KLesionBoneMT"
SOURCE_PLANS = "nnUNetPlansA3ControlledBatch4"
TARGET_PLANS = "nnUNetPlansA3CV5Fold"
FOLD_COUNT = 5
SEED = 2026
EXPECTED_POOL = 2632
EXPECTED_TEST = 293

PREPROCESSED = NNUNET_PREPROCESSED / DATASET
SPLITS = PREPROCESSED / "splits_final.json"
RECORD_DIR = EVALUATIONS / "cross_validation"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def case_pool(splits: list[dict]) -> list[str]:
    """The cases available for training, taken from the single-fold partition."""
    if len(splits) != 1:
        raise SystemExit(
            f"Expected the untouched single-fold splits file, found {len(splits)} entries. "
            "Refusing to overwrite: restore the backup first."
        )
    train, validation = list(splits[0]["train"]), list(splits[0]["val"])
    if set(train) & set(validation):
        raise SystemExit("The stored fold has train/val overlap; refusing to build folds from it.")
    return sorted(set(train) | set(validation))


def preprocessed_case_ids() -> set[str]:
    """One properties pickle per case, whatever the tensor format on disk is."""
    identifier = read_json(PREPROCESSED / f"{SOURCE_PLANS}.json")["configurations"]["2d"]["data_identifier"]
    return {path.stem for path in (PREPROCESSED / identifier).glob("*.pkl")}


def build_folds(pool: list[str]) -> list[dict]:
    splitter = KFold(n_splits=FOLD_COUNT, shuffle=True, random_state=SEED)
    folds = []
    for train_index, validation_index in splitter.split(pool):
        folds.append(
            {
                "train": [pool[i] for i in train_index],
                "val": [pool[i] for i in validation_index],
            }
        )
    return folds


def verify(folds: list[dict], pool: list[str], held_out: set[str]) -> None:
    """Every check that must hold before 23 hours of GPU time is spent on this split."""
    pool_set = set(pool)
    seen_validation: set[str] = set()
    for index, fold in enumerate(folds):
        train, validation = set(fold["train"]), set(fold["val"])
        if train & validation:
            raise SystemExit(f"fold {index}: train and val overlap")
        if train | validation != pool_set:
            raise SystemExit(f"fold {index}: train+val is not the full pool")
        if validation & seen_validation:
            raise SystemExit(f"fold {index}: validation cases repeat an earlier fold")
        if validation & held_out:
            raise SystemExit(f"fold {index}: a held-out test case leaked into validation")
        if train & held_out:
            raise SystemExit(f"fold {index}: a held-out test case leaked into training")
        seen_validation |= validation
    if seen_validation != pool_set:
        raise SystemExit("the five validation sets do not cover the pool exactly")


def write_plans() -> Path:
    source = PREPROCESSED / f"{SOURCE_PLANS}.json"
    target = PREPROCESSED / f"{TARGET_PLANS}.json"
    plans = read_json(source)
    plans["plans_name"] = TARGET_PLANS
    if "name" in plans:
        plans["name"] = TARGET_PLANS
    target.write_text(json.dumps(plans, indent=4, sort_keys=False), encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write the files instead of reporting")
    arguments = parser.parse_args()

    splits = read_json(SPLITS)
    pool = case_pool(splits)
    all_cases = preprocessed_case_ids()
    held_out = all_cases - set(pool)

    print(f"pool          : {len(pool)} cases (expected {EXPECTED_POOL})")
    print(f"held out      : {len(held_out)} cases (expected {EXPECTED_TEST})")
    if len(pool) != EXPECTED_POOL or len(held_out) != EXPECTED_TEST:
        raise SystemExit("Case counts do not match the recorded protocol; stopping.")

    folds = build_folds(pool)
    verify(folds, pool, held_out)
    for index, fold in enumerate(folds):
        print(f"fold {index}        : train {len(fold['train'])}, val {len(fold['val'])}")
    print("verification  : folds disjoint, cover the pool, no test-case leakage")

    if not arguments.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = SPLITS.with_name(f"splits_final.singlefold-backup-{stamp}.json")
    shutil.copy2(SPLITS, backup)
    print(f"backed up     : {backup}")

    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SPLITS, RECORD_DIR / "splits_final.singlefold-original.json")

    SPLITS.write_text(json.dumps(folds, indent=4, sort_keys=False), encoding="utf-8")
    print(f"wrote         : {SPLITS} ({FOLD_COUNT} folds, seed {SEED})")

    plans_path = write_plans()
    print(f"wrote         : {plans_path}")

    (RECORD_DIR / "splits_final.5fold.json").write_text(
        json.dumps(folds, indent=4, sort_keys=False), encoding="utf-8"
    )
    (RECORD_DIR / "split-provenance.json").write_text(
        json.dumps(
            {
                "created_utc": stamp,
                "dataset": DATASET,
                "fold_count": FOLD_COUNT,
                "seed": SEED,
                "splitter": "sklearn.model_selection.KFold(shuffle=True)",
                "pool_size": len(pool),
                "held_out_size": len(held_out),
                "source_plans": SOURCE_PLANS,
                "target_plans": TARGET_PLANS,
                "single_fold_backup": backup.name,
                "note": (
                    "Folds are drawn over the union of the single-fold train and val cases, so the "
                    "293 held-out test cases appear in no fold. The original single-fold split is "
                    "preserved both beside the live file and in this directory."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"recorded      : {RECORD_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
