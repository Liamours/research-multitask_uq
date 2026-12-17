"""Evaluate fixed best checkpoints using paired whole images and validation-calibrated MetaSeg."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from paths_bridge import load_paths, resolve_path  # noqa: E402

from bs80k_baselines.data import VIEWS, load_split, case_id, manual_views, read_view, read_bone
from bs80k_baselines.metrics import CLASSES, view_rows, table_five_summary, lesion_bearing_dice
from wbbs_lguq.integrations.nnunet_wbbs import prepare_wbbs_pair
from wbbs_lguq.evaluation.region_features import describe_regions
from wbbs_lguq.evaluation import fitted_scores
from filtered_dice import compute, false_positives
from sample_figures import uq

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(net, out, epoch):
    cfg = json.loads(resolve_path("repositories/experiments/configs/baselines/joint_unet.json", PATHS).read_text())
    data = resolve_path(cfg["paths"]["dataset_root"], PATHS)
    manifest = resolve_path(cfg["paths"]["manifest"], PATHS)
    groups = load_split(manifest)
    manual = manual_views(manifest)
    rows, skeleton = [], []
    for split, part in [("validation", "val"), ("test", "test")]:
        records = {(v, t): [] for v in VIEWS for t in CLASSES}
        for patient, study in groups[split]:
            case = case_id(patient)
            views = [read_view(data, patient, study, v, cfg["lesion_variant"]) for v in VIEWS]
            pair = prepare_wbbs_pair(*(torch.from_numpy(x.astype(np.float32)) for x, _ in views))
            output = net(pair.image.cuda())
            for i, view in enumerate(VIEWS):
                truth = views[i][1]
                logits = output["lesion"][0, 3*i:3*i+3]
                probs = logits.softmax(0)
                mask = probs.argmax(0).cpu().numpy()
                if part == "test":
                    rows.extend(view_rows(case, view, mask, truth))
                    if (case, view) in manual:
                        bone = read_bone(data, patient, study, view, cfg["bone_variant"])
                        pred = output["bone"][0, 13*i:13*i+13].argmax(0).cpu().numpy()
                        scores = [2 * ((pred == j) & (bone == j)).sum() / ((pred == j).sum() + (bone == j).sum())
                                  for j in range(1, 13) if (bone == j).any()]
                        skeleton.append(dict(case=case, view=view, dice=float(np.mean(scores))))
                for t, j in CLASSES.items():
                    reg, ids, pairs = describe_regions(probabilities=probs.cpu().numpy(), logits=logits.cpu().numpy(),
                        prediction=mask == j, ground_truth=truth == j, positive_class_index=j)
                    records[view, t].append(dict(case_id=case, ground_truth_pixels=int((truth == j).sum()),
                        regions=[dict(region_id=r.region_id, area=r.area, ground_truth_overlap_pixels=r.ground_truth_overlap_pixels,
                                      metaseg_features=r.metaseg_features) for r in reg],
                        ground_truth_regions=[dict(ground_truth_id=k) for k in ids],
                        overlaps=[dict(region_id=a, ground_truth_id=b, overlap_pixels=c) for a,b,c in pairs]))
        for (v,t), entries in records.items():
            d = out / "uq/methods" / part / v / t
            d.mkdir(parents=True, exist_ok=True)
            (d / "records.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in entries))
    assert len(rows) == 1172 and len(skeleton) == 345
    save(out / "test_per_image_dice.csv", rows)
    save(out / "test_skeleton_whole_view.csv", skeleton)
    raw = table_five_summary(rows)
    raw.update(benign_dice=lesion_bearing_dice(rows)["benign"],
               skeleton_whole_view=float(np.mean([r["dice"] for r in skeleton])))
    summary = dict(best_epoch=epoch, raw=raw)
    (out / "unfiltered.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    args = fitted_scores, out, "uq", list(VIEWS), "malignant", list(CLASSES), ["metaseg"], 0.95
    try:
        for view in VIEWS:
            uq.view_decisions(fitted_scores, out, "uq", view, "malignant", list(CLASSES), ["metaseg"], 0.95)
        dice = compute.model_dice(*args)
        froc = false_positives.model_false_positives(*args, [0.5, 0.3], 30, 42)
        assert froc["truth_lesions"] == 703 and dice["lb_units_no_uq"] == 203
        assert np.isclose(raw["malignant_dice"], dice["lb_no_uq"])
        summary["metaseg"] = dict(malignant_dice=dice["lb_metaseg"], **froc["methods"]["metaseg"])
    except (ValueError, IndexError) as exc:
        summary["calibration_error"] = str(exc)
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary, flush=True)
