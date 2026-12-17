"""Resolve and decode compressed dataset files by their logical (original) name.

`dataset/source/{name}/data` and `labels` hold lossless-compressed content. Images: a 2026-08-28
rename replaced each file's original extension with the codec extension outright
(`anterior.jpg` -> `anterior.png`), scoped to image files outside `archive/` and
`bs80k_bone_region_resolve/` - those two keep the older convention of appending the codec
extension rather than replacing it (`anterior.jpg` -> `anterior.jpg.png`), and neither is reached
by any current caller of this module. Tabular/text files were never part of that rename and still
get the codec extension appended, not replaced (`manifest.csv` -> `manifest.csv.bz2`). Every
script that used to open a file by its exact original name goes through here instead, so the
codec choice is resolved in one place rather than duplicated per caller.

Codecs actually used for this dataset (`C:\\dataset\\context\\naming-convention.md`'s fixed
table): PNG for all raster (every WBBS image is single-channel grayscale, never WebP - Pillow's
WebP encoder forces grayscale to RGB on save, which breaks lossless round-tripping), bz2 for
tabular/text. WebP masks exist only in `bs80k_bone_region_resolve` (RGB/RGBA, not grayscale) -
out of scope here since nothing consumes that dataset yet, same DICOM-style deferral as below.
DICOM isn't handled here: none of this project's current `dataset/source` readers touch DICOM,
and unpad58's DICOM keeps its original `.dcm` filename unchanged regardless (only its internal
transfer syntax changed) - add DICOM support here if a real caller needs it later, not
speculatively now.

No package dependency of its own (stdlib + numpy/pandas/Pillow only) so both `nnunetv2_multitask`
(hardcodes its own workspace path) and `segmentation_uncertainty_quantification` (imports
`wbbs_lguq.paths`) can import this directly by file path without needing a shared package.
"""

from __future__ import annotations

import bz2
import csv
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image

__all__ = ["resolve", "exists", "read_image", "read_rows", "read_table", "iter_files"]

# Image codec: the original extension is replaced, so a candidate is built from the stem, not
# appended to the full name. Tabular codec: still appended, since text files keep their original
# extension. Unchanged last: a file the compressor left alone (already-optimal, or explicitly
# kept_original because compressing it made it bigger, see
# context/dataset/naming-and-format-protocol.md).
_IMAGE_CODEC_EXT = ".png"
_TABULAR_CODEC_EXT = ".bz2"
_IMAGE_LOGICAL_SUFFIXES = (".jpg", ".jpeg", ".png")


def resolve(logical_path: Path | str) -> Path:
    """Given the original filename a caller already knows, find what's actually on disk."""
    logical_path = Path(logical_path)
    candidates = (
        logical_path.with_name(logical_path.stem + _IMAGE_CODEC_EXT),
        logical_path.with_name(logical_path.name + _TABULAR_CODEC_EXT),
        logical_path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no compressed or original file found for {logical_path}")


def exists(logical_path: Path | str) -> bool:
    """Whether a compressed or original file is present for this logical name."""
    try:
        resolve(logical_path)
        return True
    except FileNotFoundError:
        return False


def read_image(logical_path: Path | str) -> np.ndarray:
    """Resolve + decode a raster image. Never `.convert('L')`s - that clips 16-bit content
    instead of rescaling it; callers that specifically need 8-bit still do that themselves."""
    path = resolve(logical_path)
    with Image.open(path) as im:
        im.load()
        return np.asarray(im)


def read_rows(logical_path: Path | str) -> Iterator[dict]:
    """Resolve + decompress + `csv.DictReader`, for callers that want an iterable of dicts."""
    path = resolve(logical_path)
    opener = bz2.open if path.suffix.lower() == ".bz2" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def read_table(logical_path: Path | str) -> pd.DataFrame:
    """Resolve + `pd.read_csv`, for callers that want a DataFrame. `compression='infer'` reads
    the resolved path's own suffix, no separate bz2 handling needed here."""
    path = resolve(logical_path)
    return pd.read_csv(path, compression="infer")


def iter_files(dir_path: Path | str, logical_suffix: str) -> Iterator[Path]:
    """Codec-aware replacement for `dir_path.rglob(f'*{logical_suffix}')`.

    A renamed image's original extension is gone from its name (`anterior.jpg` and
    `anterior.png` compress to the same `anterior.png`), so for an image `logical_suffix` this
    matches every file that currently ends in `_IMAGE_CODEC_EXT`, regardless of what it started
    as. That also covers files still on the older append convention (`archive/`,
    `bs80k_bone_region_resolve/`): their name ends in `_IMAGE_CODEC_EXT` too, just with the
    original extension still present before it. Any other suffix (e.g. tabular `.csv`) only
    matches the literal suffix or that suffix plus the appended tabular codec, same as before.
    """
    dir_path = Path(dir_path)
    is_image_suffix = logical_suffix.lower() in _IMAGE_LOGICAL_SUFFIXES
    for path in dir_path.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        if is_image_suffix and name.endswith(_IMAGE_CODEC_EXT):
            yield path
        elif name.endswith(logical_suffix + _TABULAR_CODEC_EXT):
            yield path
        elif name.endswith(logical_suffix):
            yield path
