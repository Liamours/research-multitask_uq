"""Write the fold table of the camera-ready cross-validation once, from the audited dry run.

    uv run --no-project --with pandas --with numpy --with pillow --with tqdm --with scikit-learn python repositories/experiments/code/cv_runs/make_fold_table.py

Reuses `fold_proposal` of audit_splits.py (hold-out of 293 cases, five stratified patient-level folds over the rest,
identical-image copies grouped, a validation part inside each training part). Refuses to overwrite an existing table:
every model, seed and baseline reads this one file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_splits  # noqa: E402
from cv_common import ROOT, load_spec, path_of  # noqa: E402


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    spec = load_spec()
    audit_cfg = json.loads(audit_splits.CONFIG.read_text(encoding="utf-8"))
    audit_cfg["fold_proposal"] = {"folds": spec["folds"]["n_folds"], "seed": spec["folds"]["seed"],
                                  "validation_fraction": spec["folds"]["validation_fraction"],
                                  "stratify_by": spec["folds"]["stratify_by"]}
    target = path_of(spec, "fold_table")
    if target.exists():
        raise SystemExit(f"{target} exists; the fold table is written once")

    manifest = audit_splits.load_manifest(audit_cfg)
    cases = audit_splits.case_table(manifest, audit_cfg)
    duplicates = audit_splits.duplicate_images(manifest, cases, audit_cfg)
    _, entries, held_out, holdout, dropped = audit_splits.fold_proposal(cases, duplicates, audit_cfg)
    table = {
        "name": spec["name"],
        "rule": audit_cfg["fold_proposal"],
        "holdout": sorted(holdout),
        "dropped_copies_of_holdout": sorted(dropped),
        "folds": [{"train": e["train"], "val": e["val"], "test": t} for e, t in zip(entries, held_out)],
    }
    text = json.dumps(table, indent=1)
    table["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(table, indent=1), encoding="utf-8")
    sizes = [(len(f["train"]), len(f["val"]), len(f["test"])) for f in table["folds"]]
    print(f"wrote {target.relative_to(ROOT)}: hold-out {len(holdout)}, dropped {dropped}, folds (train, val, test) {sizes}")


if __name__ == "__main__":
    main()
