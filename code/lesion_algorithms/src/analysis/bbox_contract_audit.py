from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook

from src.datasets.bs80k import parse_pascal_voc_xml


def _round_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (dict, list, tuple, set)):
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


def _inside_outside_bbox(binary: np.ndarray, bbox) -> tuple[int, int]:
    bbox_mask = np.zeros_like(binary, dtype=np.uint8)
    bbox_mask[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax] = 1
    inside = int(np.count_nonzero((binary > 0) & (bbox_mask > 0)))
    outside = int(np.count_nonzero((binary > 0) & (bbox_mask == 0)))
    return inside, outside


def analyze_from_config(config: dict[str, Any], logger) -> dict[str, Any]:
    image_rows: list[dict[str, Any]] = []
    bbox_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    label_value_map = config["dataset"]["label_value_map"]
    allowed_class_values = {int(v) for v in config["dataset"].get("allowed_class_values", [0, 1, 2])}

    total_images = 0
    total_bboxes = 0
    images_missing_class = 0
    images_missing_owner = 0
    images_invalid_class_values = 0
    images_owner_id_set_mismatch = 0
    bbox_empty_count = 0
    bbox_multi_component_count = 0
    bbox_label_value_mismatch_count = 0
    bbox_with_outside_owner_pixels = 0

    for view_name, view_cfg in config["dataset"]["views"].items():
        class_root = Path(view_cfg["class_root"]).resolve()
        owner_root = Path(view_cfg["owner_root"]).resolve()
        xml_root = Path(view_cfg["xml_root"]).resolve()
        logger.info(
            "bbox contract audit view=%s class_root=%s owner_root=%s xml_root=%s",
            view_name,
            class_root,
            owner_root,
            xml_root,
        )
        for xml_path in sorted(xml_root.glob("*.xml")):
            total_images += 1
            image_id = xml_path.stem
            class_path = class_root / f"{image_id}.png"
            owner_path = owner_root / f"{image_id}.png"
            bboxes = parse_pascal_voc_xml(xml_path)
            expected_bbox_count = len(bboxes)
            total_bboxes += expected_bbox_count

            class_exists = class_path.exists()
            owner_exists = owner_path.exists()
            if not class_exists:
                images_missing_class += 1
            if not owner_exists:
                images_missing_owner += 1
            if not class_exists or not owner_exists:
                missing_rows.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "class_exists": class_exists,
                        "owner_exists": owner_exists,
                        "class_path": str(class_path),
                        "owner_path": str(owner_path),
                        "xml_path": str(xml_path),
                        "expected_bbox_count": expected_bbox_count,
                    }
                )
                continue

            class_mask = cv2.imread(str(class_path), cv2.IMREAD_UNCHANGED)
            owner_map = cv2.imread(str(owner_path), cv2.IMREAD_UNCHANGED)
            if class_mask is None or owner_map is None:
                missing_rows.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "class_exists": class_mask is not None,
                        "owner_exists": owner_map is not None,
                        "class_path": str(class_path),
                        "owner_path": str(owner_path),
                        "xml_path": str(xml_path),
                        "expected_bbox_count": expected_bbox_count,
                    }
                )
                continue
            if len(class_mask.shape) != 2:
                raise ValueError(f"Expected single-channel class mask: {class_path}")
            if len(owner_map.shape) != 2:
                raise ValueError(f"Expected single-channel owner map: {owner_path}")
            if class_mask.shape != owner_map.shape:
                raise ValueError(f"Shape mismatch class/owner: {class_path} vs {owner_path}")

            class_values = {int(v) for v in np.unique(class_mask)}
            invalid_class_values = sorted(class_values - allowed_class_values)
            if invalid_class_values:
                images_invalid_class_values += 1

            owner_ids_present = sorted(int(v) for v in np.unique(owner_map) if int(v) > 0)
            expected_owner_ids = list(range(1, expected_bbox_count + 1))
            owner_id_set_matches_xml = owner_ids_present == expected_owner_ids
            if not owner_id_set_matches_xml:
                images_owner_id_set_mismatch += 1

            image_rows.append(
                {
                    "view": view_name,
                    "image_id": image_id,
                    "xml_path": str(xml_path),
                    "class_path": str(class_path),
                    "owner_path": str(owner_path),
                    "expected_bbox_count": expected_bbox_count,
                    "owner_ids_present_count": len(owner_ids_present),
                    "owner_max_id": max(owner_ids_present, default=0),
                    "owner_id_set_matches_xml": owner_id_set_matches_xml,
                    "owner_ids_present": ",".join(str(v) for v in owner_ids_present),
                    "expected_owner_ids": ",".join(str(v) for v in expected_owner_ids),
                    "class_values_present": ",".join(str(v) for v in sorted(class_values)),
                    "invalid_class_values": ",".join(str(v) for v in invalid_class_values),
                    "class_values_valid": len(invalid_class_values) == 0,
                }
            )

            for bbox_index, bbox in enumerate(bboxes):
                owner_id = bbox_index + 1
                expected_label_value = _label_value_for(bbox.label, label_value_map)
                owner_binary = (owner_map == owner_id).astype(np.uint8)
                owner_area = int(np.count_nonzero(owner_binary))
                component_count, component_areas = _component_stats(owner_binary)
                inside_pixels, outside_pixels = _inside_outside_bbox(owner_binary, bbox)

                class_values_for_owner = sorted(
                    int(v) for v in np.unique(class_mask[owner_binary > 0])
                ) if owner_area > 0 else []
                class_value_matches_expected = (
                    owner_area == 0 or class_values_for_owner == [expected_label_value]
                )

                if owner_area == 0:
                    bbox_empty_count += 1
                if component_count > 1:
                    bbox_multi_component_count += 1
                if not class_value_matches_expected:
                    bbox_label_value_mismatch_count += 1
                if outside_pixels > 0:
                    bbox_with_outside_owner_pixels += 1

                bbox_rows.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "bbox_index": bbox_index,
                        "owner_id": owner_id,
                        "bbox_label": bbox.label,
                        "expected_label_value": expected_label_value,
                        "owner_area_px": owner_area,
                        "owner_component_count": component_count,
                        "owner_largest_component_area_px": component_areas[0] if component_areas else 0,
                        "owner_second_component_area_px": component_areas[1] if len(component_areas) > 1 else 0,
                        "owner_inside_bbox_pixels": inside_pixels,
                        "owner_outside_bbox_pixels": outside_pixels,
                        "owner_is_single_component": component_count == 1,
                        "owner_is_empty": owner_area == 0,
                        "class_values_for_owner": ",".join(str(v) for v in class_values_for_owner),
                        "class_value_matches_expected": class_value_matches_expected,
                        "bbox_xmin": bbox.xmin,
                        "bbox_ymin": bbox.ymin,
                        "bbox_xmax": bbox.xmax,
                        "bbox_ymax": bbox.ymax,
                        "bbox_width": bbox.width,
                        "bbox_height": bbox.height,
                        "bbox_area_px": bbox.area,
                    }
                )

    summary = {
        "total_images_in_xml": total_images,
        "total_bounding_boxes_in_xml": total_bboxes,
        "images_missing_class_mask": images_missing_class,
        "images_missing_owner_map": images_missing_owner,
        "images_with_invalid_class_values": images_invalid_class_values,
        "images_with_owner_id_set_mismatch": images_owner_id_set_mismatch,
        "bbox_empty_count": bbox_empty_count,
        "bbox_multi_component_count": bbox_multi_component_count,
        "bbox_single_component_count": sum(1 for row in bbox_rows if row["owner_component_count"] == 1),
        "bbox_label_value_mismatch_count": bbox_label_value_mismatch_count,
        "bbox_with_outside_owner_pixels": bbox_with_outside_owner_pixels,
        "bbox_contract_pass_count": sum(
            1
            for row in bbox_rows
            if row["owner_component_count"] == 1
            and row["class_value_matches_expected"]
        ),
    }

    output_root = Path(config["output"]["save_dir"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    workbook_path = output_root / config["output"]["excel_name"]

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "summary"
    _write_sheet(ws_summary, [{"metric": key, "value": value} for key, value in summary.items()])
    ws_images = wb.create_sheet("images")
    _write_sheet(ws_images, image_rows)
    ws_bboxes = wb.create_sheet("bboxes")
    _write_sheet(ws_bboxes, bbox_rows)
    ws_missing = wb.create_sheet("missing_files")
    _write_sheet(ws_missing, missing_rows)
    wb.save(workbook_path)

    return {
        "summary": summary,
        "workbook_path": str(workbook_path),
        "image_count": len(image_rows),
        "bbox_count": len(bbox_rows),
    }
