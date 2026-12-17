from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook

from src.datasets.bs80k import parse_pascal_voc_xml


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


def _label_value_for(label: str, label_value_map: dict[str, Any]) -> int:
    normalized = label.strip().lower()
    for key, value in label_value_map.items():
        if str(key).strip().lower() == normalized:
            return int(value)
    raise KeyError(f"Missing label mapping for bbox label: {label}")


def _component_stats(binary: np.ndarray) -> tuple[int, list[int]]:
    if not np.any(binary):
        return 0, []
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    areas = [int(stats[label_id, cv2.CC_STAT_AREA]) for label_id in range(1, int(n_labels))]
    areas.sort(reverse=True)
    return len(areas), areas


def _owner_id_for(bbox_index: int) -> int:
    return int(bbox_index) + 1


def analyze_from_config(config: dict[str, Any], logger) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing_masks: list[dict[str, Any]] = []
    label_value_map = config["dataset"].get("label_value_map", {})

    for view_name, view_cfg in config["dataset"]["views"].items():
        owner_root = Path(view_cfg["owner_root"]).resolve()
        class_root_cfg = view_cfg.get("class_root")
        class_root = Path(class_root_cfg).resolve() if class_root_cfg else None
        xml_root = Path(view_cfg["xml_root"]).resolve()
        logger.info(
            "patch count view=%s owner_root=%s class_root=%s xml_root=%s",
            view_name,
            owner_root,
            class_root,
            xml_root,
        )
        for xml_path in sorted(xml_root.glob("*.xml")):
            image_id = xml_path.stem
            owner_path = owner_root / f"{image_id}.png"
            class_path = (class_root / f"{image_id}.png") if class_root is not None else None
            if not owner_path.exists():
                logger.warning("missing owner map view=%s image=%s", view_name, image_id)
                missing_masks.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "owner_path": str(owner_path),
                        "class_path": str(class_path) if class_path is not None else None,
                        "xml_path": str(xml_path),
                    }
                )
                continue
            owner_map = cv2.imread(str(owner_path), cv2.IMREAD_UNCHANGED)
            if owner_map is None:
                logger.warning("unreadable owner map view=%s image=%s", view_name, image_id)
                missing_masks.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "owner_path": str(owner_path),
                        "class_path": str(class_path) if class_path is not None else None,
                        "xml_path": str(xml_path),
                    }
                )
                continue
            if len(owner_map.shape) != 2:
                raise ValueError(f"Expected single-channel owner map: {owner_path}")

            class_mask = None
            if class_path is not None and class_path.exists():
                class_mask = cv2.imread(str(class_path), cv2.IMREAD_UNCHANGED)
                if class_mask is None:
                    raise ValueError(f"Cannot read class mask: {class_path}")
                if len(class_mask.shape) != 2:
                    raise ValueError(f"Expected single-channel class mask: {class_path}")

            bboxes = parse_pascal_voc_xml(xml_path)
            for bbox_index, bbox in enumerate(bboxes):
                owner_id = _owner_id_for(bbox_index)
                owner_roi = owner_map[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax]
                owner_binary = (owner_roi == owner_id).astype(np.uint8)
                owner_component_count, owner_component_areas = _component_stats(owner_binary)
                owner_area = int(np.count_nonzero(owner_binary))
                label_value = _label_value_for(bbox.label, label_value_map) if label_value_map else None

                class_component_count = None
                class_component_areas: list[int] = []
                class_area = None
                if class_mask is not None and label_value is not None:
                    class_roi = class_mask[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax]
                    class_binary = (class_roi == label_value).astype(np.uint8)
                    class_component_count, class_component_areas = _component_stats(class_binary)
                    class_area = int(np.count_nonzero(class_binary))

                row = {
                    "view": view_name,
                    "image_id": image_id,
                    "bbox_index": bbox_index,
                    "owner_id": owner_id,
                    "bbox_label": bbox.label,
                    "label_value": label_value,
                    "owner_path": str(owner_path),
                    "class_path": str(class_path) if class_path is not None else None,
                    "xml_path": str(xml_path),
                    "bbox_xmin": bbox.xmin,
                    "bbox_ymin": bbox.ymin,
                    "bbox_xmax": bbox.xmax,
                    "bbox_ymax": bbox.ymax,
                    "bbox_width": bbox.width,
                    "bbox_height": bbox.height,
                    "bbox_area_px": bbox.area,
                    "owner_area_px": owner_area,
                    "owner_patch_count": owner_component_count,
                    "owner_largest_patch_area_px": owner_component_areas[0] if owner_component_areas else 0,
                    "owner_second_patch_area_px": owner_component_areas[1] if len(owner_component_areas) > 1 else 0,
                    "owner_third_patch_area_px": owner_component_areas[2] if len(owner_component_areas) > 2 else 0,
                    "class_area_px": class_area,
                    "class_patch_count": class_component_count,
                    "class_largest_patch_area_px": class_component_areas[0] if class_component_areas else 0,
                    "class_second_patch_area_px": class_component_areas[1] if len(class_component_areas) > 1 else 0,
                    "class_third_patch_area_px": class_component_areas[2] if len(class_component_areas) > 2 else 0,
                    "has_multiple_patches": owner_component_count > 1,
                }
                rows.append(row)

    patch_hist = Counter(int(row["owner_patch_count"]) for row in rows)
    summary = {
        "total_bboxes": len(rows),
        "missing_masks": len(missing_masks),
        "multi_patch_bboxes": sum(1 for row in rows if row["has_multiple_patches"]),
        "single_patch_bboxes": sum(1 for row in rows if row["owner_patch_count"] == 1),
        "empty_bboxes": sum(1 for row in rows if row["owner_patch_count"] == 0),
        "max_patch_count": max((int(row["owner_patch_count"]) for row in rows), default=0),
        "mean_patch_count": float(np.mean([row["owner_patch_count"] for row in rows])) if rows else 0.0,
    }
    summary_rows = [{"metric": key, "value": value} for key, value in summary.items()]
    hist_rows = [{"patch_count": key, "bbox_count": value} for key, value in sorted(patch_hist.items())]

    output_root = Path(config["output"]["save_dir"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    workbook_path = output_root / config["output"]["excel_name"]

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "summary"
    _write_sheet(ws_summary, summary_rows)
    ws_hist = wb.create_sheet("patch_histogram")
    _write_sheet(ws_hist, hist_rows)
    ws_bboxes = wb.create_sheet("bboxes")
    _write_sheet(ws_bboxes, rows)
    ws_missing = wb.create_sheet("missing_masks")
    _write_sheet(ws_missing, missing_masks)
    wb.save(workbook_path)

    return {
        "summary": summary,
        "workbook_path": str(workbook_path),
        "bbox_count": len(rows),
    }
