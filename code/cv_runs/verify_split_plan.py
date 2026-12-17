"""Read-only check of the frozen BS-80K comparisons. Pass --images to rehash raw PNGs."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from cv_common import load_spec, path_of, validate_folds
from prepare_nnunet_data import split_entries


def sha(data):
    return hashlib.sha256(data).hexdigest()


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_settings(plan):
    expected = {(i, 42) for i in range(5)}
    seeds = {(0, s) for s in (42, 43, 44)}
    settings = plan["settings"]
    pairs = [(r["fold"], r["training_seed"]) for r in settings]
    assert len(pairs) == 7 and set(pairs) == expected | seeds
    assert plan["split_seed"] == 42 and plan["training_seed_changes_membership"] is False
    for pair, r in zip(pairs, settings):
        assert r["five_fold"] is (pair in expected) and r["three_seed"] is (pair in seeds)
        assert r["assignment_column"] == f"fold_{pair[0]}"


def check_images(scans, images):
    views = set()
    groups = defaultdict(set)
    for r in scans:
        key = r["patient_id"], r["study_id"], r["view"]
        assert key not in views
        views.add(key)
        groups[r["pixel_sha256"]].add(key[0])
        if images:
            from PIL import Image
            p = images / key[0] / key[1] / (key[2] + ".png")
            assert sha(p.read_bytes()) == r["file_sha256"], p
            with Image.open(p) as image:
                assert image.size == (256, 1024) and image.mode == "L"
                assert sha(image.tobytes()) == r["pixel_sha256"], p
    if images:
        assert sum(1 for _ in images.glob("patient_*/study_*/*.png")) == len(views)
    return views, groups


def verify(images=None):
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    spec = load_spec()
    table = validate_folds(spec)
    folder = path_of(spec, "fold_table").parent
    plan = json.loads((folder / "split_plan.json").read_text())
    check_settings(plan)
    assert spec["seeds"] == [42, 43, 44] and table["rule"]["seed"] == spec["folds"]["seed"] == 42
    assert folder / plan["fold_table"] == path_of(spec, "fold_table")
    digest = table.pop("sha256")
    assert digest == sha(json.dumps(table, indent=1).encode()) == plan["fold_table_content_sha256"]
    assignments = folder / plan["patient_assignments"]
    manifest = path_of(spec, "manifest")
    inventory = folder / "scan_inventory.csv"
    assert sha(assignments.read_bytes()) == plan["patient_assignments_sha256"]
    assert sha(manifest.read_bytes()) == plan["source_manifest_sha256"]
    assert sha(inventory.read_bytes()) == plan["scan_inventory_sha256"]
    assert plan["skeleton_targets"] == dict(anterior="skeleton_anterior", posterior="skeleton_posterior",
                                            allowed="manual", ignored="ignore")
    views, groups = check_images(records(inventory), images)
    labels, studies, history = {}, {}, {}
    for r in records(manifest):
        p, study, v = r["patient_id"], r["study_id"], r["view"]
        assert (p, study, v) in views and v in ("anterior", "posterior")
        assert studies.setdefault(p, study) == study
        assert history.setdefault(p, r["split"]) == r["split"]
        if r["mask_set"] == "skeleton_masks":
            assert (p, v) not in labels and r["source"] in ("manual", "predicted")
            labels[p, v] = r["source"]
    assert len(views) == len(labels) == 2 * len(studies) == 6494
    assert Counter(history.values()) == dict(train=2340, validation=292, test=293, unused=322)
    rows = records(assignments)
    patients = {r["patient_id"]: r for r in rows}
    assert len(patients) == len(rows) == 2925
    assert set(patients) == {p for p in history if history[p] != "unused"}
    assert set(table["holdout"]) == {r["case_id"] for p,r in patients.items() if history[p] == "test"}
    for p, r in patients.items():
        assert r["case_id"] == f"bs80k_{int(p.split('_')[1]):04d}" and r["study_id"] == studies[p]
        for v in ("anterior", "posterior"):
            use = labels[p, v] == "manual" and r["case_id"] not in table["dropped_copies_of_holdout"]
            assert r["skeleton_" + v] == ("manual" if use else "ignore"), (p, v)
    roles = dict(holdout=table["holdout"], excluded=table["dropped_copies_of_holdout"])
    for i, fold in enumerate(table["folds"]):
        col = f"fold_{i}"
        for role, cases in (fold | roles).items():
            assert sorted(r["case_id"] for r in rows if r[col] == role) == sorted(cases), (i,role)
        for group in groups.values():
            members = [patients[p] for p in group if p in patients]
            active = {r[col] for r in members if r[col] != "excluded"}
            assert len(active) <= 1, (i, group, active)
            assert all(r["duplicate_group"] == min(x["case_id"] for x in members) for r in members)
        counts = Counter(r[col] for r in rows)
        assert counts == dict(train=1893 if i==0 else 1894, val=211, test=527 if i==0 else 526, holdout=293, excluded=1)
        print("Fold", i, dict(counts))
    for dataset in {m["dataset_name"] for m in spec["models"].values()}:
        path = path_of(spec, "nnunet_preprocessed") / dataset / "splits_final.json"
        assert json.loads(path.read_text()) == split_entries(table), dataset
    print("Verified 7 settings, 2,631 unique out-of-fold patients and", len(views), "scan records.")
    print("Exact duplicate view groups:", sum(len(g)>1 for g in groups.values()), "Raw PNGs rehashed:", bool(images))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path)
    verify(parser.parse_args().images)
