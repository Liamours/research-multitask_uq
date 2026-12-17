"""BS-80K views, hotspot masks and the case split of the MAUF-Net paper.

The split is the `split` column of the Zenodo manifest (2,340 train, 292 validation, 293 test cases, random 80/10/10 of the case
identifiers with seed 42). Both views of a case are in the same split. A view is one 1024 x 256 grayscale image, its mask has
0 background, 1 benign hotspot and 2 malignant hotspot; a view without hotspot boxes has no mask file and an all-zero mask.
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

RAW_DIR = "data/whole_body-raster-raw"
LESION_DIR = "labels/whole_body-lesion-segmentation"
VIEWS = ("anterior", "posterior")
SPLITS = ("train", "validation", "test")


def case_id(patient: str) -> str:
    return f"bs80k_{int(patient.split('_')[1]):04d}"


def load_split(manifest: Path) -> dict[str, list[tuple[str, str]]]:
    """Return {split: sorted [(patient_id, study_id)]} from the skeleton rows of the Zenodo manifest."""
    found: dict[str, set[tuple[str, str]]] = {name: set() for name in SPLITS}
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["mask_set"] == "skeleton_masks" and row["split"] in found:
                found[row["split"]].add((row["patient_id"], row["study_id"]))
    return {name: sorted(items) for name, items in found.items()}


def load_fold(manifest: Path, fold_table: Path, fold: int) -> dict[str, list[tuple[str, str]]]:
    """Camera-ready split of one fold: train and validation of the fold, its out-of-fold part as "test", and the fixed "holdout".

    The fold table (datasets/folds/folds-261114.json) lists case ids; the study of each patient comes from the manifest.
    """
    import json

    studies = {case_id(patient): (patient, study) for items in load_split(manifest).values() for patient, study in items}
    table = json.loads(fold_table.read_text(encoding="utf-8"))
    entry = table["folds"][fold]
    pick = lambda ids: [studies[c] for c in ids]  # noqa: E731
    return {"train": pick(entry["train"]), "validation": pick(entry["val"]), "test": pick(entry["test"]), "holdout": pick(table["holdout"])}


def manual_views(manifest: Path) -> set[tuple[str, str]]:
    """(case id, view) of every view whose skeleton mask was annotated by hand."""
    with manifest.open(encoding="utf-8", newline="") as handle:
        return {(case_id(r["patient_id"]), r["view"]) for r in csv.DictReader(handle) if r["mask_set"] == "skeleton_masks" and r["source"] == "manual"}


def manual_views_from_folds(patient_folds: Path) -> set[tuple[str, str]]:
    """(case id, view) marked 'manual' in datasets/folds/patient_folds.csv."""
    allowed: set[tuple[str, str]] = set()
    with patient_folds.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cid = row["case_id"]
            for view in VIEWS:
                flag = row[f"skeleton_{view}"]
                if flag not in ("manual", "ignore"):
                    raise ValueError(f"Unexpected skeleton_{view} flag for {cid}: {flag!r}")
                if flag == "manual":
                    allowed.add((cid, view))
    return allowed


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    return array[..., 0] if array.ndim == 3 else array


def read_view(dataset_root: Path, patient: str, study: str, view: str, lesion_variant: str) -> tuple[np.ndarray, np.ndarray]:
    """One view as (image uint8 [H, W], mask uint8 [H, W])."""
    image = read_gray(dataset_root / RAW_DIR / patient / study / f"{view}.png")
    path = dataset_root / LESION_DIR / lesion_variant / patient / study / f"{view}.png"
    mask = read_gray(path) if path.is_file() else np.zeros_like(image)
    return image, mask


BONE_DIR = "labels/bone_region-segmentation"
BONE_IGNORE_INDEX = -100


def read_bone(dataset_root: Path, patient: str, study: str, view: str, bone_variant: str) -> np.ndarray:
    """Skeleton mask of one view, 0 background and 1 to 12 the skeleton regions (manual or predicted, see the manifest)."""
    return read_gray(dataset_root / BONE_DIR / bone_variant / patient / study / f"{view}.png")


class ViewDataset(Dataset):
    """Every view of the given cases. Training items are random crops, evaluation items are the whole view.

    crop: (height, width) of the training crop, None for whole views.
    lesion_crop_probability: chance that a crop is centered on a random hotspot pixel when the view has one.
    """

    def __init__(self, dataset_root: Path, items: list[tuple[str, str]], lesion_variant: str, crop: tuple[int, int] | None = None,
                 lesion_crop_probability: float = 0.5, augment=None, seed: int = 42, bone_variant: str | None = None,
                 manual_bone_views: set[tuple[str, str]] | None = None, bone_ignore_index: int = BONE_IGNORE_INDEX):
        self.root = dataset_root
        self.lesion_variant = lesion_variant
        self.bone_variant = bone_variant  # set for the joint model: the item mask is then [2, H, W] (hotspot, skeleton)
        self.manual_bone_views = manual_bone_views
        self.bone_ignore_index = bone_ignore_index
        self.entries = [(patient, study, view) for patient, study in items for view in VIEWS]
        self.crop = crop
        self.lesion_crop_probability = lesion_crop_probability
        self.augment = augment
        self.random = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.entries)

    def _crop(self, image: np.ndarray, mask: np.ndarray, extra: np.ndarray | None = None):
        height, width = self.crop
        rows, cols = image.shape
        top = int(self.random.integers(0, rows - height + 1))
        left = int(self.random.integers(0, cols - width + 1))
        hits = np.argwhere(mask > 0)
        if len(hits) and self.random.random() < self.lesion_crop_probability:
            y, x = hits[int(self.random.integers(0, len(hits)))]
            top = int(np.clip(y - height // 2, 0, rows - height))
            left = int(np.clip(x - width // 2, 0, cols - width))
        window = (slice(top, top + height), slice(left, left + width))
        if extra is None:
            return image[window], mask[window]
        return image[window], mask[window], extra[window]

    def __getitem__(self, index: int):
        import torch

        patient, study, view = self.entries[index]
        image, mask = read_view(self.root, patient, study, view, self.lesion_variant)
        if self.bone_variant:
            if self.manual_bone_views is not None and (case_id(patient), view) not in self.manual_bone_views:
                bone = np.full(mask.shape, self.bone_ignore_index, dtype=np.int64)
            else:
                bone = read_bone(self.root, patient, study, view, self.bone_variant).astype(np.int64)
            if self.crop is not None:
                image, mask, bone = self._crop(image, mask, bone)
            tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32) / 255.0)[None]
            both = torch.from_numpy(np.stack([mask.astype(np.int64), bone]))
            return tensor, both, int(VIEWS.index(view))
        if self.crop is not None:
            image, mask = self._crop(image, mask)
        if self.augment is not None:
            out = self.augment(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32) / 255.0)[None]
        return tensor, torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64)), int(VIEWS.index(view))
