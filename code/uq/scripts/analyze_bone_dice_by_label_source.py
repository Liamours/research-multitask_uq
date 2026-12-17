"""Per-case bone Dice, split by manual against generated label source.

Only aggregate bone Dice existed before this script, so the stated limitation, that bone
metrics partly measure agreement with another network rather than a human annotation, could
not be split by label provenance. This computes bone Dice per case and view for every
bone-capable model, joins it against the manifest's manual/pseudo source flag, and compares
the two groups.

Per-case Dice is the macro average of the binary Dice score, from the same
wbbs_lguq.metrics.segmentation.dice_score used throughout the rest of this package, over the
bone-region labels present in that case's ground truth (background excluded). This is a
different average than nnU-Net's own per-label pooled evaluator, so the overall mean here is
not expected to equal the previously reported aggregate exactly; it is reported alongside as a
sanity check.

Writes a per-case table and a summary to output/analyses/bone_dice_by_label_source/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats

from wbbs_lguq.metrics.segmentation import dice_score
from wbbs_lguq.paths import DATASET_ROOT, NNUNET_LESION_BONE_DATASET, WORKSPACE

# dataset_compressed_io.py sits at repo/ root, outside this package - reached by path. See that
# file's own docstring for why.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dataset_compressed_io import read_table as _read_table_compressed

NNUNET_RAW = NNUNET_LESION_BONE_DATASET
MANIFEST = DATASET_ROOT / "bs80k" / "labels" / "bone_region-segmentation" / "manifest.csv"
SPLIT_FILE = NNUNET_RAW / "split_seed42.csv"
OUT = WORKSPACE / "output" / "analyses" / "bone_dice_by_label_source"

N_LABELS = 12  # background excluded

# (pretty name, predicted bone PNG path template) for the six bone-capable models.
NNUNET_MODELS = {
    "nnU-Net, multi-task-head": WORKSPACE / "output" / "evaluations"
    / "a2_dual_head_100epoch_best_latest" / "A2_dual_head_best" / "test"
    / "predictions" / "bone",
    "nnU-Net + CBAM, multi-task-head": WORKSPACE / "output" / "evaluations"
    / "a2_dual_head_cbam_100epoch_best_latest" / "A2_dual_head_cbam_best" / "test"
    / "predictions" / "bone",
    "nnU-Net, multi-task-decoder": WORKSPACE / "output" / "evaluations"
    / "a3_dual_decoder_100epoch_best_latest" / "A3_dual_decoder_best" / "test"
    / "predictions" / "bone",
    "nnU-Net + CBAM, multi-task-decoder": WORKSPACE / "output" / "evaluations"
    / "a3_dual_decoder_cbam_100epoch_best_latest" / "A3_dual_decoder_cbam_best" / "test"
    / "predictions" / "bone",
}
SEGFORMER_MODELS = {
    "SegFormer, multi-task-head": WORKSPACE / "output" / "inferences" / "segformer"
    / "dual_head" / "test",
    "SegFormer, multi-task-decoder": WORKSPACE / "output" / "inferences" / "segformer"
    / "dual_decoder" / "test",
}


def load_gt(case: str, view: str) -> np.ndarray:
    suffix = "0000" if view == "anterior" else "0001"
    return np.array(Image.open(NNUNET_RAW / "labelsTr" / "bone" / f"{case}_{suffix}.png"))


def load_nnunet_pred(root, case: str, view: str) -> np.ndarray:
    return np.array(Image.open(root / view / f"{case}.png"))


def load_segformer_pred(root, case: str, view: str) -> np.ndarray:
    return np.array(Image.open(root / case / f"bone_{view}.png"))


def per_case_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    present = sorted(set(np.unique(gt).tolist()) - {0})
    if not present:
        return float("nan")
    scores = []
    for label in present:
        p = torch.from_numpy(pred == label)
        g = torch.from_numpy(gt == label)
        scores.append(dice_score(p, g))
    return float(np.mean(scores))


def load_manifest() -> pd.DataFrame:
    man = _read_table_compressed(MANIFEST)
    man = man[man["dataset"] == "pseudo_label"].copy()
    man["case_id"] = "bs80k_" + man["patient_id"].str.replace(
        "patient_", "", regex=False).str[1:]
    return man[["case_id", "view", "source"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(SPLIT_FILE)
    test_cases = sorted(split.loc[split["split"] == "test", "case_id"])
    source = load_manifest()

    rows = []
    for name, root in {**NNUNET_MODELS, **SEGFORMER_MODELS}.items():
        loader = load_nnunet_pred if name in NNUNET_MODELS else load_segformer_pred
        for case in test_cases:
            for view in ("anterior", "posterior"):
                gt = load_gt(case, view)
                pred = loader(root, case, view)
                d = per_case_dice(pred, gt)
                rows.append({"model": name, "case_id": case, "view": view, "bone_dice": d})
        print(f"{name}: {sum(1 for r in rows if r['model'] == name)} case-views scored")

    df = pd.DataFrame(rows)
    df = df.merge(source, on=["case_id", "view"], how="left")
    missing = df["source"].isna().sum()
    if missing:
        print(f"WARNING: {missing} case-views had no manifest source match")
    df = df.dropna(subset=["source"])
    df.to_csv(OUT / "per_case_bone_dice.csv", index=False)

    lines = ["# Per-case bone Dice by label source, test split\n",
             "Per-case Dice is the macro average of binary Dice over the bone-region labels "
             "present in that case's ground truth. Source: manual or model-generated "
             "(pseudo) bone-region annotation, from the dataset manifest.\n"]
    lines.append(f"Case-views scored per model: {len(test_cases) * 2}. "
                 f"Matched to a label source: {len(df) // 6}.\n")

    lines.append("## Overall mean, all six models pooled, against the previously reported "
                 "aggregate\n")
    lines.append(f"Per-case macro-average bone Dice, all models and views pooled: "
                 f"{df['bone_dice'].mean():.4f} (SD {df['bone_dice'].std():.4f}, "
                 f"n={len(df)}).\n")

    lines.append("## By model, manual against generated source\n")
    lines.append("| Model | Manual mean | Manual SD | Generated mean | Generated SD | "
                 "Manual n | Generated n | Mann-Whitney p |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in {**NNUNET_MODELS, **SEGFORMER_MODELS}:
        sub = df[df["model"] == name]
        man = sub.loc[sub["source"] == "manual", "bone_dice"].dropna()
        gen = sub.loc[sub["source"] == "pseudo", "bone_dice"].dropna()
        u = stats.mannwhitneyu(man, gen, alternative="two-sided") if len(man) and len(gen) \
            else None
        p = f"{u.pvalue:.4g}" if u else "n/a"
        lines.append(f"| {name} | {man.mean():.4f} | {man.std():.4f} | {gen.mean():.4f} | "
                     f"{gen.std():.4f} | {len(man)} | {len(gen)} | {p} |")

    lines.append("\n## Pooled across all six models\n")
    man = df.loc[df["source"] == "manual", "bone_dice"].dropna()
    gen = df.loc[df["source"] == "pseudo", "bone_dice"].dropna()
    u = stats.mannwhitneyu(man, gen, alternative="two-sided")
    lines.append(f"Manual: {man.mean():.4f} +/- {man.std():.4f} (n={len(man)}). "
                 f"Generated: {gen.mean():.4f} +/- {gen.std():.4f} (n={len(gen)}). "
                 f"Mann-Whitney p = {u.pvalue:.4g}.\n")

    text = "\n".join(lines) + "\n"
    (OUT / "bone_dice_by_label_source.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
