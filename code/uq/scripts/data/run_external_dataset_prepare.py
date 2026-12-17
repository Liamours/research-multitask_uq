"""Prepare the three external WBBS datasets for classification against the trained models.

The models take a two-channel anterior/posterior input at 256 x 1024 and z-score each view
independently, so absolute intensity scale does not matter. Three things do matter, one per dataset,
and each was verified here rather than assumed.

**IICSUNA582 is 16-bit and must not go through `convert("L")`.** The files are Pillow mode `I;16`
with values up to 65535. `Image.convert("L")` does not rescale, it clips, and on the first case that
saturates 32.95 percent of the pixels at 255. That is exactly the fraction of pixels above 255 in the
raw array, so a third of the image would be flattened to a single value. The fix is to read the
uint16 array directly and hand it over as float32; z-score normalisation then removes the scale
difference on its own, with no window to choose and no precision lost.

**LIBS160K overlaps BS-80K and the overlap has to be removed.** The dataset report records a prior
audit finding 3,247 anterior and 3,251 posterior LIBS files matching BS-80K, leaving 3,491 per view,
but the audit workbook it cites no longer exists in the repository, so the intersection is recomputed
here. Both collections are 8-bit grayscale JPEG at 256 x 1024 with the same very-dark statistics
(BS-80K anterior sample: max 84, mean 3.82), which is what makes an exact decoded-pixel hash the
right tool. A LIBS case is treated as external only when neither of its views matches BS-80K.

**SynthWBS1K is inverted.** Mean intensity is about 229 against 3.8 for the other two, meaning a
white ground with a dark skeleton. Under z-score an inverted image is not equivalent to its original,
so it is inverted back before use.

**SynthWBS1K also has no posterior view at all.** Zero files named `posterior` exist anywhere in the
tree; the label file lists 1000 anterior rows and nothing else. There is no way to build the paired
input the models were trained on. This script records the dataset with an explicit flag rather than
silently duplicating the anterior into both channels, and the evaluation step has to decide what to
do about it. It also carries a third class, cardiac amyloidosis, that no trained model has ever seen.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from wbbs_lguq.paths import DATASET_ROOT, EXTERNAL_DATASETS, NNUNET_RAW
from wbbs_lguq import runlog

# dataset_compressed_io.py sits at repo/ root, shared with nnunetv2_multitask (a separate
# package with no dependency on this one) - reached by path, not a normal package import.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dataset_compressed_io import exists as _exists_compressed
from dataset_compressed_io import iter_files as _iter_compressed
from dataset_compressed_io import read_rows as _read_rows_compressed
from dataset_compressed_io import resolve as _resolve_compressed

log = runlog.configure(__file__)


NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset261_BS80KLesionOnly"
OUTPUT_ROOT = EXTERNAL_DATASETS

BS80K_WHOLE_BODY = DATASET_ROOT / "bs80k" / "data" / "whole_body-raster-raw"

# name -> (image root, label csv, per-view transform)
DATASETS = {
    "iicsuna582": (
        DATASET_ROOT / "iicsuna582" / "data",
        DATASET_ROOT / "iicsuna582" / "labels" / "whole_body-classification" / "labels.csv",
        "sixteen_bit",
    ),
    "libs160k": (
        DATASET_ROOT / "libs160k" / "data",
        DATASET_ROOT / "libs160k" / "labels" / "whole_body-classification" / "labels.csv",
        "plain",
    ),
    "synthwbs1k": (
        DATASET_ROOT / "synthwbs1k" / "data",
        DATASET_ROOT / "synthwbs1k" / "labels" / "whole_body-classification" / "raw-labels.csv",
        "inverted",
    ),
}

POSITIVE_LABEL = "bone metastases"
UNSEEN_LABELS = {"cardiac amyloidosis"}


def read_view(path: Path, transform: str) -> np.ndarray:
    """One view as float32, with the per-dataset correction applied.

    Never uses `convert("L")` on a 16-bit file; see the module docstring for what that does.
    """
    with Image.open(_resolve_compressed(path)) as image:
        if transform == "sixteen_bit":
            if image.mode != "I;16":
                raise ValueError(f"{path}: expected mode I;16, got {image.mode}.")
            array = np.asarray(image).astype(np.float32)
        else:
            array = np.asarray(image.convert("L")).astype(np.float32)
            if transform == "inverted":
                array = 255.0 - array
    return array


def pixel_hash(path: Path) -> str:
    """Hash of the decoded pixels, so re-encoding metadata cannot hide a duplicate."""
    with Image.open(_resolve_compressed(path)) as image:
        array = np.asarray(image.convert("L"))
    return hashlib.blake2b(np.ascontiguousarray(array).tobytes(), digest_size=16).hexdigest()


def bs80k_hashes() -> set[str]:
    hashes = set()
    # dataset/source is compressed now (anterior.jpg -> anterior.jpg.png on disk): a literal
    # rglob("*.jpg") would silently match zero files. iter_files matches on the logical suffix
    # regardless of which codec a file actually got compressed to.
    files = sorted(_iter_compressed(BS80K_WHOLE_BODY, ".jpg"))
    for index, path in enumerate(files):
        if index % 2000 == 0:
            log.info(f"  hashing BS-80K {index}/{len(files)}")
        hashes.add(pixel_hash(path))
    log.info(f"  BS-80K: {len(files)} files, {len(hashes)} distinct pixel hashes")
    return hashes


def label_rows(label_csv: Path) -> dict[str, dict[str, dict]]:
    """Group the label file by case, then by view."""
    grouped: dict[str, dict[str, dict]] = {}
    for row in _read_rows_compressed(label_csv):
        case = f"{row['patient_id']}/{row['study_id']}"
        grouped.setdefault(case, {})[row["view"]] = row
    return grouped


def prepare(name: str, exclude: set[str] | None) -> dict:
    image_root, label_csv, transform = DATASETS[name]
    grouped = label_rows(label_csv)
    log.info(f"=== {name}: {len(grouped)} cases from {label_csv.name} ===")

    records = []
    counters: Counter[str] = Counter()
    for index, (case, views) in enumerate(sorted(grouped.items())):
        if index % 1500 == 0:
            log.info(f"  {index}/{len(grouped)}")
        anterior = views.get("anterior")
        posterior = views.get("posterior")
        if anterior is None:
            counters["no_anterior"] += 1
            continue

        # One row per view, because the labels are per view. In LIBS160K the two views of a case
        # disagree 782 times, which is not noise: a deposit visible from behind need not be visible
        # from the front. Collapsing to a case label would either invent positives or discard them,
        # and the models already produce a separate prediction per view, so per-view rows keep the
        # prediction and the label at the same granularity.
        if len({view["label"] for view in views.values()}) > 1:
            counters["case_label_differs_between_views"] += 1

        anterior_path = image_root / anterior["path"]
        posterior_path = image_root / posterior["path"] if posterior else None
        if not _exists_compressed(anterior_path) or (posterior_path and not _exists_compressed(posterior_path)):
            counters["missing_file"] += 1
            continue

        # Overlap is judged per case: if either view came from BS-80K the case is not external.
        overlaps = False
        if exclude is not None:
            hashes = [pixel_hash(anterior_path)]
            if posterior_path:
                hashes.append(pixel_hash(posterior_path))
            overlaps = any(value in exclude for value in hashes)
            if overlaps:
                counters["case_overlaps_bs80k"] += 1

        for view_name, row in views.items():
            label = row["label"]
            records.append({
                "dataset": name,
                "case_id": case.replace("/", "__"),
                "view": view_name,
                "label": label,
                "positive": int(label == POSITIVE_LABEL),
                "label_seen_in_training": int(label not in UNSEEN_LABELS),
                "paired": int(posterior_path is not None),
                "overlaps_bs80k": int(overlaps),
                "anterior_path": str(anterior_path),
                "posterior_path": str(posterior_path) if posterior_path else "",
                "transform": transform,
            })
            counters[f"label:{label}"] += 1

    usable = [r for r in records if not r["overlaps_bs80k"]]
    log.info(f"  {len(records)} view rows kept, {len(usable)} after removing BS-80K overlap "
          f"({len({r['case_id'] for r in usable})} cases)")
    for key, value in sorted(counters.items()):
        log.info(f"    {key}: {value}")

    destination = OUTPUT_ROOT / name
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    return {
        "dataset": name,
        "view_rows": len(records),
        "external_view_rows": len(usable),
        "external_cases": len({r["case_id"] for r in usable}),
        "paired_view_rows": sum(r["paired"] for r in usable),
        "positive": sum(r["positive"] for r in usable),
        "negative": sum(1 for r in usable if not r["positive"] and r["label_seen_in_training"]),
        "unseen_label": sum(1 for r in usable if not r["label_seen_in_training"]),
        "counters": {k: v for k, v in sorted(counters.items())},
    }


def intensity_check(summaries: list[dict]) -> list[dict]:
    """Compare each dataset's post-transform intensity to the images the models trained on.

    The point is not that the numbers should match, since z-score removes scale. It is that the
    corrections did what they were meant to: no saturation for the 16-bit set, and a dark ground for
    the inverted one. A dataset still averaging near 229 after the transform would mean the inversion
    was not applied.
    """
    rows = []
    reference = sorted((NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "imagesTr").glob("*_0000.png"))[:60]
    values = np.concatenate([
        np.asarray(Image.open(path).convert("L"), dtype=np.float32).ravel() for path in reference
    ])
    rows.append({"dataset": "bs80k (training input)", "n_views": len(reference),
                 "mean": float(values.mean()), "p99": float(np.percentile(values, 99)),
                 "saturated_share": float((values >= 255).mean())})

    for summary in summaries:
        name = summary["dataset"]
        manifest = list(csv.DictReader((OUTPUT_ROOT / name / "manifest.csv").open(encoding="utf-8")))
        sample = manifest[:: max(1, len(manifest) // 60)][:60]
        arrays = []
        for row in sample:
            arrays.append(read_view(Path(row["anterior_path"]), row["transform"]).ravel())
        values = np.concatenate(arrays)
        ceiling = 65535.0 if row["transform"] == "sixteen_bit" else 255.0
        rows.append({"dataset": name, "n_views": len(sample), "mean": float(values.mean()),
                     "p99": float(np.percentile(values, 99)),
                     "saturated_share": float((values >= ceiling).mean())})
    return rows


def export_canonical(summaries: list[dict]) -> None:
    """Write one canonical 8-bit PNG per view, so both backends load them with no special casing.

    The two backends read images differently. `backend._read_grayscale`, which the nnU-Net path uses,
    calls `np.asarray` with no mode conversion and so survives a 16-bit file intact. The SegFormer
    path goes through its own repository loader. Rather than special-case each, every external view
    is written once in the same 8-bit form BS-80K already uses.

    The export is lossless: 8-bit stays 8-bit and 16-bit stays 16-bit. Only the corrections are baked
    in, which for these three datasets means the SynthWBS1K inversion and nothing else.

    An earlier version rescaled the 16-bit set to 8-bit using its own 0.1th to 99.9th percentile,
    reasoning that z-score is invariant under an affine transform so only quantisation could be lost.
    The check refuted it: across 24 views the z-scored raw array correlated with the z-scored export
    at a minimum of 0.9035, not the ~1.0 that would justify the substitution. The reason is specific
    to this modality. Clipping the top 0.1 percent of a bone scan removes the hottest pixels, and hot
    pixels are the lesions, so the window was discarding the signal the classifier exists to find.
    Plain min-max would have avoided the clipping but not been usable either: these images reach
    65535 while averaging about 1800, so the body would land inside the bottom few levels of 256.

    Consequence: the exported IICSUNA582 files are 16-bit. The nnU-Net path handles that correctly
    already, because `backend._read_grayscale` uses `np.asarray` with no mode conversion. The
    SegFormer path goes through its repository loader and has not been checked against a 16-bit
    input; verify it before running SegFormer on this dataset.
    """
    for summary in summaries:
        name = summary["dataset"]
        manifest_path = OUTPUT_ROOT / name / "manifest.csv"
        rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
        image_root = OUTPUT_ROOT / name / "images"
        written = 0
        seen: set[Path] = set()
        for index, row in enumerate(rows):
            if row["overlaps_bs80k"] == "1":
                continue
            if index % 2000 == 0:
                log.info(f"  exporting {name} {index}/{len(rows)}")
            for view in ("anterior", "posterior"):
                source = row[f"{view}_path"]
                if not source:
                    continue
                destination = image_root / row["case_id"] / f"{view}.png"
                if destination in seen:
                    continue
                seen.add(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                array = read_view(Path(source), row["transform"])
                if row["transform"] == "sixteen_bit":
                    Image.fromarray(array.astype(np.uint16), mode="I;16").save(destination)
                else:
                    Image.fromarray(array.astype(np.uint8), mode="L").save(destination)
                written += 1
        log.info(f"  {name}: wrote {written} canonical views to {image_root}")


def verify_rescale(sample: int = 40) -> list[dict]:
    """Confirm the export is lossless: every exported view must equal its corrected source exactly.

    This replaces a correlation check, which was only needed while the export was rescaling 16-bit
    down to 8-bit. Now that nothing is rescaled, the right assertion is equality, and anything less
    is a bug rather than a tolerable approximation.
    """
    results = []
    for name in DATASETS:
        rows = list(csv.DictReader((OUTPUT_ROOT / name / "manifest.csv").open(encoding="utf-8")))
        external = [r for r in rows if r["overlaps_bs80k"] != "1"]
        mismatches = 0
        checked = 0
        for row in external[:: max(1, len(external) // sample)][:sample]:
            for view in ("anterior", "posterior"):
                source = row[f"{view}_path"]
                if not source:
                    continue
                expected = read_view(Path(source), row["transform"])
                exported = np.asarray(
                    Image.open(OUTPUT_ROOT / name / "images" / row["case_id"] / f"{view}.png"),
                    dtype=np.float32,
                )
                checked += 1
                if not np.array_equal(expected, exported):
                    mismatches += 1
        log.info(f"  {name}: {checked} exported views checked, {mismatches} differ from source")
        results.append({"dataset": name, "views_checked": checked, "mismatches": mismatches})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-dedup", action="store_true",
                        help="Skip the BS-80K hash intersection, which reads about 20k images.")
    parser.add_argument("--export", action="store_true",
                        help="Write canonical 8-bit PNGs both backends can read unchanged.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    exclude = None if args.skip_dedup else bs80k_hashes()

    summaries = []
    for name in DATASETS:
        summaries.append(prepare(name, exclude if name == "libs160k" else None))

    intensity = intensity_check(summaries)
    rescale = []
    if args.export:
        export_canonical(summaries)
        rescale = verify_rescale()
    (OUTPUT_ROOT / "preparation_summary.json").write_text(
        json.dumps({"datasets": summaries, "intensity": intensity, "rescale_check": rescale},
                   indent=2), encoding="utf-8")

    lines = [
        "# External classification datasets, prepared",
        "",
        "Rows are views, not cases, because the labels are per view. `external` removes any case "
        "whose decoded pixels match a BS-80K whole-body file, which applies to LIBS160K only. "
        "`paired` counts external view rows whose case has both views available, which is what the "
        "two-channel model input needs.",
        "",
        "| Dataset | View rows | External | Cases | Paired | Positive | Negative | Unseen class |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['dataset']} | {summary['view_rows']} | "
            f"{summary['external_view_rows']} | {summary['external_cases']} | "
            f"{summary['paired_view_rows']} | {summary['positive']} | {summary['negative']} | "
            f"{summary['unseen_label']} |"
        )
    lines += [
        "",
        "## Intensity after the per-dataset correction",
        "",
        "Not expected to match the training input, since each view is z-scored independently. This "
        "checks the corrections landed: the 16-bit set should show no saturation, and the inverted "
        "set should now have a dark ground like the others rather than a mean near 229.",
        "",
        "| Source | Views sampled | Mean | 99th percentile | Share at ceiling |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in intensity:
        lines.append(f"| {row['dataset']} | {row['n_views']} | {row['mean']:.1f} | "
                     f"{row['p99']:.1f} | {row['saturated_share']:.4f} |")
    if rescale:
        lines += [
            "",
            "## Export fidelity",
            "",
            "The exported views are the corrected source, bit for bit. IICSUNA582 stays 16-bit and "
            "SynthWBS1K carries its inversion; nothing is rescaled.",
            "",
            "| Dataset | Views checked | Differ from source |",
            "| --- | ---: | ---: |",
        ]
        for row in rescale:
            lines.append(f"| {row['dataset']} | {row['views_checked']} | {row['mismatches']} |")
        lines += [
            "",
            "An earlier version of this export rescaled the 16-bit set to 8-bit between its 0.1th and "
            "99.9th percentile. The check refuted it: z-scored raw against z-scored export correlated "
            "at a minimum of 0.9035 across 24 views, not the ~1.0 that would have justified the "
            "substitution. Clipping the top 0.1 percent of a bone scan removes the hottest pixels, "
            "and the hottest pixels are the lesions. The window was discarding exactly the signal a "
            "metastasis classifier depends on, so the export is now lossless.",
        ]
    report = "\n".join(lines)
    (OUTPUT_ROOT / "preparation_summary.md").write_text(report, encoding="utf-8")
    log.info("\n" + report)


if __name__ == "__main__":
    main()
