from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook, load_workbook

from src.datasets.bbox import BBox
from src.datasets.bs80k import load_grayscale_image, parse_pascal_voc_xml


def _round_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    return value


def _write_sheet(ws, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    ws.append(headers)
    for row in rows:
        ws.append([_round_value(row.get(header)) for header in headers])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _load_issue_rows(workbook_path: Path) -> list[dict[str, Any]]:
    wb = load_workbook(workbook_path, read_only=True)
    ws = wb["bboxes"]
    rows = ws.iter_rows(values_only=True)
    headers = list(next(rows))
    issues: list[dict[str, Any]] = []
    for values in rows:
        row = {str(header): values[index] for index, header in enumerate(headers)}
        patch_value = row.get("owner_patch_count", row.get("patch_count", 0))
        patch_count = int(patch_value)
        if patch_count == 1:
            continue
        row["owner_patch_count"] = patch_count
        row["issue_type"] = "missing" if patch_count == 0 else "multi_patch"
        issues.append(row)
    return issues


def _to_bbox(row: dict[str, Any]) -> BBox:
    return BBox(
        xmin=int(row["bbox_xmin"]),
        ymin=int(row["bbox_ymin"]),
        xmax=int(row["bbox_xmax"]),
        ymax=int(row["bbox_ymax"]),
        label=str(row["bbox_label"]),
    )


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


def _label_value_for(label: str, label_value_map: dict[str, Any]) -> int:
    normalized = label.strip().lower()
    for key, value in label_value_map.items():
        if str(key).strip().lower() == normalized:
            return int(value)
    raise KeyError(f"Missing label mapping for bbox label: {label}")


def _label_color(label_value: int) -> tuple[int, int, int]:
    return (0, 255, 0) if label_value == 1 else (0, 0, 255)


def _other_label_color(label_value: int) -> tuple[int, int, int]:
    return (255, 255, 0) if label_value == 1 else (0, 165, 255)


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
    crop_binary: np.ndarray,
    bbox: BBox,
    offset_x: int,
    offset_y: int,
    color: tuple[int, int, int],
) -> np.ndarray:
    output = image.copy()
    if np.any(crop_binary):
        overlay = output.copy()
        overlay[crop_binary > 0] = color
        output = cv2.addWeighted(overlay, 0.25, output, 0.75, 0.0)
    start = (bbox.xmin - offset_x, bbox.ymin - offset_y)
    end = (bbox.xmax - offset_x - 1, bbox.ymax - offset_y - 1)
    cv2.rectangle(output, start, end, color, 1)
    return output


def _build_panel(
    image_path: Path,
    class_mask_path: Path,
    owner_path: Path,
    bbox: BBox,
    bbox_index: int,
    xml_bboxes: list[BBox],
    label_value_map: dict[str, Any],
    crop_width: int,
    crop_height: int,
) -> np.ndarray:
    image = load_grayscale_image(image_path)
    class_mask = cv2.imread(str(class_mask_path), cv2.IMREAD_UNCHANGED)
    owner_map = cv2.imread(str(owner_path), cv2.IMREAD_UNCHANGED)
    if class_mask is None:
        raise FileNotFoundError(f"Cannot read class mask: {class_mask_path}")
    if owner_map is None:
        raise FileNotFoundError(f"Cannot read owner map: {owner_path}")

    h, w = image.shape
    x0, y0, x1, y1 = _crop_bounds(bbox, w, h, crop_width, crop_height)
    crop_image = image[y0:y1, x0:x1]
    label_value = _label_value_for(bbox.label, label_value_map)
    color = _label_color(label_value)
    current_owner_id = bbox_index + 1

    raw_panel = _to_bgr(crop_image)
    bbox_panel = _draw_bbox(_to_bgr(crop_image), bbox, x0, y0, color)
    seg_panel = _to_bgr(crop_image)
    crop_owner = owner_map[y0:y1, x0:x1]

    for other_index, other_bbox in enumerate(xml_bboxes):
        if other_index == bbox_index:
            continue
        overlap_x0 = max(bbox.xmin, other_bbox.xmin)
        overlap_y0 = max(bbox.ymin, other_bbox.ymin)
        overlap_x1 = min(bbox.xmax, other_bbox.xmax)
        overlap_y1 = min(bbox.ymax, other_bbox.ymax)
        if overlap_x1 <= overlap_x0 or overlap_y1 <= overlap_y0:
            continue
        other_label_value = _label_value_for(other_bbox.label, label_value_map)
        other_binary = (crop_owner == (other_index + 1)).astype(np.uint8)
        seg_panel = _draw_segmentation(
            seg_panel,
            other_binary,
            other_bbox,
            x0,
            y0,
            _other_label_color(other_label_value),
        )

    current_binary = (crop_owner == current_owner_id).astype(np.uint8)
    seg_panel = _draw_segmentation(seg_panel, current_binary, bbox, x0, y0, color)

    target_height = max(raw_panel.shape[0], bbox_panel.shape[0], seg_panel.shape[0])
    panels = []
    for panel in (raw_panel, bbox_panel, seg_panel):
        if panel.shape[0] != target_height:
            pad = target_height - panel.shape[0]
            panel = cv2.copyMakeBorder(panel, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        panels.append(panel)

    spacer = np.zeros((target_height, 12, 3), dtype=np.uint8)
    return np.concatenate([panels[0], spacer, panels[1], spacer, panels[2]], axis=1)


def export_component_issue_samples(config: dict[str, Any], logger) -> dict[str, Any]:
    patch_count_path = Path(config["input"]["patch_count_workbook"]).resolve()
    image_roots = {key: Path(value).resolve() for key, value in config["dataset"]["image_roots"].items()}
    mask_roots = {key: Path(value).resolve() for key, value in config["dataset"]["mask_roots"].items()}
    owner_roots = {key: Path(value).resolve() for key, value in config["dataset"]["owner_roots"].items()}
    xml_roots = {key: Path(value).resolve() for key, value in config["dataset"]["xml_roots"].items()}
    label_value_map = config["dataset"]["label_value_map"]
    image_output_dir = Path(config["output"]["image_dir"]).resolve()
    workbook_path = Path(config["output"]["excel_path"]).resolve()
    crop_width = int(config["render"].get("crop_width", 128))
    crop_height = int(config["render"].get("crop_height", 128))

    image_output_dir.mkdir(parents=True, exist_ok=True)
    workbook_path.parent.mkdir(parents=True, exist_ok=True)

    issues = _load_issue_rows(patch_count_path)
    logger.info("loaded issue rows count=%s workbook=%s", len(issues), patch_count_path)

    exported_rows: list[dict[str, Any]] = []
    for row in issues:
        view = str(row["view"])
        image_id = str(row["image_id"])
        bbox_index = int(row["bbox_index"])
        bbox = _to_bbox(row)
        image_path = image_roots[view] / f"{image_id}.jpg"
        mask_path = mask_roots[view] / f"{image_id}.png"
        owner_path = owner_roots[view] / f"{image_id}.png"
        xml_path = xml_roots[view] / f"{image_id}.xml"
        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask: {mask_path}")
        if not owner_path.exists():
            raise FileNotFoundError(f"Missing owner map: {owner_path}")
        if not xml_path.exists():
            raise FileNotFoundError(f"Missing xml: {xml_path}")

        xml_bboxes = parse_pascal_voc_xml(xml_path)
        if bbox_index >= len(xml_bboxes):
            raise IndexError(f"bbox_index out of range for {xml_path}: {bbox_index}")

        panel = _build_panel(
            image_path,
            mask_path,
            owner_path,
            bbox,
            bbox_index,
            xml_bboxes,
            label_value_map,
            crop_width,
            crop_height,
        )
        save_name = (
            f"{row['issue_type']}_{view}_{image_id}_bbox{bbox_index}_patches{int(row['owner_patch_count'])}_"
            f"{str(row['bbox_label']).lower()}.png"
        )
        save_path = image_output_dir / save_name
        ok = cv2.imwrite(str(save_path), panel)
        if not ok:
            raise OSError(f"Cannot write image: {save_path}")

        exported = dict(row)
        exported["image_path"] = str(image_path)
        exported["mask_path"] = str(mask_path)
        exported["owner_path"] = str(owner_path)
        exported["xml_path"] = str(xml_path)
        exported["sample_path"] = str(save_path)
        exported_rows.append(exported)
        logger.info(
            "exported issue_type=%s view=%s image=%s bbox=%s patch_count=%s",
            row["issue_type"],
            view,
            image_id,
            bbox_index,
            row["owner_patch_count"],
        )

    summary = {
        "issue_count": len(exported_rows),
        "missing_count": sum(1 for row in exported_rows if row["issue_type"] == "missing"),
        "multi_patch_count": sum(1 for row in exported_rows if row["issue_type"] == "multi_patch"),
        "max_patch_count": max((int(row["owner_patch_count"]) for row in exported_rows), default=0),
    }
    summary_rows = [{"metric": key, "value": value} for key, value in summary.items()]

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "summary"
    _write_sheet(ws_summary, summary_rows)
    ws_issues = wb.create_sheet("issues")
    _write_sheet(ws_issues, exported_rows)
    wb.save(workbook_path)

    return {
        "summary": summary,
        "workbook_path": str(workbook_path),
        "image_dir": str(image_output_dir),
    }
