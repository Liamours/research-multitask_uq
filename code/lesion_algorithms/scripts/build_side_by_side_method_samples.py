from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ANALYSIS_ROOT = Path(r"results/analyses/lesion_algorithms")
DATASET_ROOT = Path(r"datasets/source/bs80k/labels/whole_body-lesion-segmentation")
RAW_ROOTS = {
    "anterior": Path(r"datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyANT"),
    "posterior": Path(r"datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyPOST"),
}
XML_ROOTS = {
    "anterior": Path(r"datasets/source/bs80k/labels/whole_body-lesion-bb\ant"),
    "posterior": Path(r"datasets/source/bs80k/labels/whole_body-lesion-bb\post"),
}
MANIFEST_PATH = ANALYSIS_ROOT / "side_by_side" / "otsu_random_walker_grabcut_manifest_1pct.txt"
CROP_WIDTH = 192
CROP_HEIGHT = 192
BBOX_ALPHA = 0.25
SEG_ALPHA = 0.75

try:
    from src.datasets.bs80k import parse_pascal_voc_xml
except ImportError:
    import sys

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from src.datasets.bs80k import parse_pascal_voc_xml


@dataclass(frozen=True)
class SampleRecord:
    view: str
    image_id: str
    bbox_index: int
    label: str


def _label_value(label: str) -> int:
    normalized = label.strip().lower()
    return 2 if normalized in {"abnormal", "metastasis", "malignant"} else 1


def _label_color(label_value: int) -> tuple[int, int, int]:
    return (0, 255, 0) if label_value == 1 else (0, 0, 255)


def _crop_bounds(xmin: int, ymin: int, xmax: int, ymax: int, width: int, height: int) -> tuple[int, int, int, int]:
    cx = (xmin + xmax) // 2
    cy = (ymin + ymax) // 2
    x0 = cx - (CROP_WIDTH // 2)
    y0 = cy - (CROP_HEIGHT // 2)
    x1 = x0 + CROP_WIDTH
    y1 = y0 + CROP_HEIGHT

    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > width:
        x0 -= x1 - width
        x1 = width
    if y1 > height:
        y0 -= y1 - height
        y1 = height

    return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


def _pad_to_height(image: np.ndarray, target_height: int) -> np.ndarray:
    if image.shape[0] == target_height:
        return image
    pad = target_height - image.shape[0]
    return cv2.copyMakeBorder(image, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _collect_records() -> list[SampleRecord]:
    records: list[SampleRecord] = []
    for view, xml_root in XML_ROOTS.items():
        for xml_path in sorted(xml_root.glob("*.xml")):
            image_id = xml_path.stem
            for bbox_index, bbox in enumerate(parse_pascal_voc_xml(xml_path)):
                records.append(
                    SampleRecord(
                        view=view,
                        image_id=image_id,
                        bbox_index=bbox_index,
                        label=bbox.label,
                    )
                )
    return records


def _pick_evenly_spaced(items: list[SampleRecord], count: int) -> list[SampleRecord]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    chosen: list[SampleRecord] = []
    used: set[int] = set()
    total = len(items)
    for i in range(count):
        index = min(total - 1, math.floor((i + 0.5) * total / count))
        while index in used and index + 1 < total:
            index += 1
        while index in used and index - 1 >= 0:
            index -= 1
        used.add(index)
        chosen.append(items[index])
    return chosen


def _pick_balanced(records: list[SampleRecord], count: int) -> list[SampleRecord]:
    groups: dict[tuple[str, int], list[SampleRecord]] = defaultdict(list)
    for record in records:
        groups[(record.view, _label_value(record.label))].append(record)
    ordered_keys = sorted(groups.keys())
    base = count // len(ordered_keys)
    remainder = count % len(ordered_keys)
    chosen: list[SampleRecord] = []
    for index, key in enumerate(ordered_keys):
        take = base + (1 if index < remainder else 0)
        chosen.extend(_pick_evenly_spaced(groups[key], take))
    return sorted(chosen, key=lambda item: (item.view, item.image_id, item.bbox_index))


def _render_panel(method_name: str, record: SampleRecord) -> np.ndarray:
    raw_path = RAW_ROOTS[record.view] / f"{record.image_id}.jpg"
    mask_path = DATASET_ROOT / method_name / record.view / f"{record.image_id}.png"
    owner_path = DATASET_ROOT / f"{method_name}_owner" / record.view / f"{record.image_id}.png"

    raw = cv2.imread(str(raw_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    owner = cv2.imread(str(owner_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(raw_path)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if owner is None:
        raise FileNotFoundError(owner_path)

    bboxes = parse_pascal_voc_xml(XML_ROOTS[record.view] / f"{record.image_id}.xml")
    bbox = bboxes[record.bbox_index]
    x0, y0, x1, y1 = _crop_bounds(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax, raw.shape[1], raw.shape[0])

    crop = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    crop_owner = owner[y0:y1, x0:x1]
    owner_id = record.bbox_index + 1
    label_color = _label_color(_label_value(record.label))

    bbox_overlay = crop.copy()
    p0 = (bbox.xmin - x0, bbox.ymin - y0)
    p1 = (bbox.xmax - x0 - 1, bbox.ymax - y0 - 1)
    cv2.rectangle(bbox_overlay, p0, p1, label_color, -1)
    crop = cv2.addWeighted(bbox_overlay, BBOX_ALPHA, crop, 1.0 - BBOX_ALPHA, 0.0)
    cv2.rectangle(crop, p0, p1, label_color, 1)

    seg_overlay = crop.copy()
    seg_overlay[crop_owner == owner_id] = label_color
    crop = cv2.addWeighted(seg_overlay, SEG_ALPHA, crop, 1.0 - SEG_ALPHA, 0.0)
    return crop


def _sample_name(index: int, record: SampleRecord) -> str:
    return f"{index:02d}_{record.view}_{record.image_id}_bbox{record.bbox_index}_{record.label.strip().lower()}.png"


def _write_manifest(records: list[SampleRecord]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{record.view},{record.image_id},{record.bbox_index},{record.label}" for record in records]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=str)
    args = parser.parse_args()

    method_names = [
        "otsu_morphology-guarded_smooth",
        "random_walker_seeded",
        "grabcut_seeded_context",
    ]
    total_images = sum(len(list(xml_root.glob("*.xml"))) for xml_root in XML_ROOTS.values())
    sample_count = max(1, math.ceil(total_images * 0.01))
    records = _pick_balanced(_collect_records(), sample_count)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(records)

    for index, record in enumerate(records, start=1):
        images = [_render_panel(method_name, record) for method_name in method_names]
        target_height = max(image.shape[0] for image in images)
        padded = [_pad_to_height(image, target_height) for image in images]
        spacer = np.zeros((target_height, 16, 3), dtype=np.uint8)
        merged = np.concatenate([padded[0], spacer, padded[1], spacer, padded[2]], axis=1)
        cv2.imwrite(str(output_dir / _sample_name(index, record)), merged)


if __name__ == "__main__":
    main()
