from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.datasets.bs80k import load_grayscale_image, parse_pascal_voc_xml
from src.datasets.bbox import BBox


@dataclass(frozen=True)
class SampleRecord:
    view: str
    image_id: str
    bbox_index: int
    label: str
    image_path: Path
    xml_path: Path
    mask_path: Path
    bbox: BBox


def _label_value(label: str, roi_mask: np.ndarray) -> int:
    normalized = label.strip().lower()
    if normalized in {"abnormal", "metastasis", "malignant"}:
        return 2
    if normalized in {"normal", "benign"}:
        return 1
    values, counts = np.unique(roi_mask[roi_mask > 0], return_counts=True)
    if len(values) == 0:
        return 1
    return int(values[int(np.argmax(counts))])


def _collect_records(
    raw_root: Path,
    xml_root: Path,
    mask_root: Path | None,
    view: str,
) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    for xml_path in sorted(xml_root.glob("*.xml")):
        image_id = xml_path.stem
        image_path = raw_root / f"{image_id}.jpg"
        mask_path = (mask_root / f"{image_id}.png") if mask_root is not None else Path()
        if not image_path.exists():
            continue
        for bbox_index, bbox in enumerate(parse_pascal_voc_xml(xml_path)):
            records.append(
                SampleRecord(
                    view=view,
                    image_id=image_id,
                    bbox_index=bbox_index,
                    label=bbox.label,
                    image_path=image_path,
                    xml_path=xml_path,
                    mask_path=mask_path,
                    bbox=bbox,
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
    groups: dict[tuple[str, str], list[SampleRecord]] = defaultdict(list)
    for record in records:
        key = (record.view, record.label.strip().lower())
        groups[key].append(record)
    ordered_keys = sorted(groups.keys())
    base = count // len(ordered_keys)
    remainder = count % len(ordered_keys)
    chosen: list[SampleRecord] = []
    for index, key in enumerate(ordered_keys):
        take = base + (1 if index < remainder else 0)
        chosen.extend(_pick_evenly_spaced(groups[key], take))
    return sorted(chosen, key=lambda item: (item.view, item.label.lower(), item.image_id, item.bbox_index))


def _record_key(record: SampleRecord) -> tuple[str, str, int]:
    return (record.view, record.image_id, record.bbox_index)


def _manifest_path() -> Path:
    return Path(r"results/analyses/lesion_algorithms\sample_manifest_50.json")


def _save_manifest(records: list[SampleRecord], path: Path) -> None:
    payload = [
        {
            "view": record.view,
            "image_id": record.image_id,
            "bbox_index": record.bbox_index,
            "label": record.label,
        }
        for record in records
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def _load_manifest_records(path: Path, records: list[SampleRecord]) -> list[SampleRecord]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    record_map = {_record_key(record): record for record in records}
    selected: list[SampleRecord] = []
    missing: list[tuple[str, str, int]] = []
    for item in payload:
        key = (str(item["view"]), str(item["image_id"]), int(item["bbox_index"]))
        record = record_map.get(key)
        if record is None:
            missing.append(key)
            continue
        selected.append(record)
    if missing:
        raise KeyError(f"Missing manifest records for method: {missing[:5]}")
    return selected


def _crop_bounds(
    bbox: BBox,
    width: int,
    height: int,
    crop_width: int,
    crop_height: int,
) -> tuple[int, int, int, int]:
    cx = (bbox.xmin + bbox.xmax) // 2
    cy = (bbox.ymin + bbox.ymax) // 2
    half_w = crop_width // 2
    half_h = crop_height // 2
    x0 = cx - half_w
    y0 = cy - half_h
    x1 = x0 + crop_width
    y1 = y0 + crop_height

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

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(width, x1)
    y1 = min(height, y1)
    return x0, y0, x1, y1


def _to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _label_color(label_value: int) -> tuple[int, int, int]:
    return (0, 255, 0) if label_value == 1 else (0, 0, 255)


def _draw_bbox(
    image: np.ndarray,
    bbox: BBox,
    offset_x: int,
    offset_y: int,
    color: tuple[int, int, int],
) -> np.ndarray:
    output = image.copy()
    start = (bbox.xmin - offset_x, bbox.ymin - offset_y)
    end = (bbox.xmax - offset_x - 1, bbox.ymax - offset_y - 1)
    cv2.rectangle(output, start, end, color, 1)
    return output


def _draw_segmentation(
    image: np.ndarray,
    crop_mask: np.ndarray,
    bbox: BBox,
    offset_x: int,
    offset_y: int,
    label_value: int,
) -> np.ndarray:
    output = image.copy()
    binary = (crop_mask == label_value).astype(np.uint8)
    color = _label_color(label_value)
    if np.any(binary):
        overlay = output.copy()
        overlay[binary > 0] = color
        output = cv2.addWeighted(overlay, 0.25, output, 0.75, 0.0)
    start = (bbox.xmin - offset_x, bbox.ymin - offset_y)
    end = (bbox.xmax - offset_x - 1, bbox.ymax - offset_y - 1)
    cv2.rectangle(output, start, end, color, 1)
    return output


def _build_panel(record: SampleRecord, crop_width: int, crop_height: int) -> np.ndarray:
    image = load_grayscale_image(record.image_path)
    mask = cv2.imread(str(record.mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {record.mask_path}")

    h, w = image.shape
    x0, y0, x1, y1 = _crop_bounds(record.bbox, w, h, crop_width, crop_height)
    crop_image = image[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    roi_mask = mask[record.bbox.ymin:record.bbox.ymax, record.bbox.xmin:record.bbox.xmax]
    label_value = _label_value(record.label, roi_mask)
    color = _label_color(label_value)

    raw_panel = _to_bgr(crop_image)
    bbox_panel = _draw_bbox(_to_bgr(crop_image), record.bbox, x0, y0, color)
    seg_panel = _draw_segmentation(_to_bgr(crop_image), crop_mask, record.bbox, x0, y0, label_value)

    target_height = max(raw_panel.shape[0], bbox_panel.shape[0], seg_panel.shape[0])
    panels = []
    for panel in (raw_panel, bbox_panel, seg_panel):
        if panel.shape[0] != target_height:
            pad = target_height - panel.shape[0]
            panel = cv2.copyMakeBorder(panel, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        panels.append(panel)

    spacer = np.zeros((target_height, 12, 3), dtype=np.uint8)
    return np.concatenate([panels[0], spacer, panels[1], spacer, panels[2]], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=str)
    parser.add_argument("--method-name", type=str, default="otsu_morphology-guarded_smooth")
    parser.add_argument("--manifest-path", type=str, default=str(_manifest_path()))
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--crop-width", type=int, default=128)
    parser.add_argument("--crop-height", type=int, default=128)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    method_root = Path(r"datasets/source/bs80k/labels/whole_body-lesion-segmentation") / str(args.method_name)
    manifest_path = Path(args.manifest_path).resolve()

    canonical_anterior = _collect_records(
        raw_root=Path(r"datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyANT"),
        xml_root=Path(r"datasets/source/bs80k/labels/whole_body-lesion-bb\ant"),
        mask_root=None,
        view="anterior",
    )
    canonical_posterior = _collect_records(
        raw_root=Path(r"datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyPOST"),
        xml_root=Path(r"datasets/source/bs80k/labels/whole_body-lesion-bb\post"),
        mask_root=None,
        view="posterior",
    )
    canonical_records = canonical_anterior + canonical_posterior

    method_anterior = _collect_records(
        raw_root=Path(r"datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyANT"),
        xml_root=Path(r"datasets/source/bs80k/labels/whole_body-lesion-bb\ant"),
        mask_root=method_root / "anterior",
        view="anterior",
    )
    method_posterior = _collect_records(
        raw_root=Path(r"datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyPOST"),
        xml_root=Path(r"datasets/source/bs80k/labels/whole_body-lesion-bb\post"),
        mask_root=method_root / "posterior",
        view="posterior",
    )
    method_records = method_anterior + method_posterior

    if not manifest_path.exists():
        selected = _pick_balanced(canonical_records, args.count)
        _save_manifest(selected, manifest_path)
    selected = _load_manifest_records(manifest_path, method_records)
    for index, record in enumerate(selected, start=1):
        panel = _build_panel(record, args.crop_width, args.crop_height)
        save_name = f"{index:02d}_{record.view}_{record.image_id}_bbox{record.bbox_index}_{record.label.lower()}.png"
        cv2.imwrite(str(output_dir / save_name), panel)


if __name__ == "__main__":
    main()
