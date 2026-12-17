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


def _bbox_union_mask(shape: tuple[int, int], xml_path: Path) -> tuple[np.ndarray, int]:
    h, w = shape
    union = np.zeros((h, w), dtype=np.uint8)
    bboxes = parse_pascal_voc_xml(xml_path)
    for bbox in bboxes:
        xmin = max(0, min(w, bbox.xmin))
        xmax = max(0, min(w, bbox.xmax))
        ymin = max(0, min(h, bbox.ymin))
        ymax = max(0, min(h, bbox.ymax))
        if xmax > xmin and ymax > ymin:
            union[ymin:ymax, xmin:xmax] = 1
    return union, len(bboxes)


def _distance_outside_bbox(mask_binary: np.ndarray, bbox_union: np.ndarray) -> int:
    outside_points = np.argwhere((mask_binary > 0) & (bbox_union == 0))
    if len(outside_points) == 0:
        return 0
    bbox_points = np.argwhere(bbox_union > 0)
    if len(bbox_points) == 0:
        return 0
    y_min = bbox_points[:, 0].min()
    y_max = bbox_points[:, 0].max()
    x_min = bbox_points[:, 1].min()
    x_max = bbox_points[:, 1].max()
    max_dist = 0
    for y, x in outside_points:
        dx = 0 if x_min <= x <= x_max else min(abs(x - x_min), abs(x - x_max))
        dy = 0 if y_min <= y <= y_max else min(abs(y - y_min), abs(y - y_max))
        max_dist = max(max_dist, max(dx, dy))
    return int(max_dist)


def _outside_components(binary: np.ndarray) -> tuple[int, list[dict[str, int]]]:
    if not np.any(binary):
        return 0, []
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    rows: list[dict[str, int]] = []
    for label_id in range(1, int(n_labels)):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        rows.append(
            {
                "component_index": label_id - 1,
                "component_x": x,
                "component_y": y,
                "component_width": w,
                "component_height": h,
                "component_area_px": area,
            }
        )
    rows.sort(key=lambda row: row["component_area_px"], reverse=True)
    return len(rows), rows


def analyze_from_config(config: dict[str, Any], logger) -> dict[str, Any]:
    image_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    total_images = 0
    images_with_outside = 0
    total_outside_pixels = 0
    total_mask_pixels = 0
    allowed_outside = bool(config.get("policy", {}).get("allow_outside_bbox", False))

    for view_name, view_cfg in config["dataset"]["views"].items():
        mask_root = Path(view_cfg["mask_root"]).resolve()
        xml_root = Path(view_cfg["xml_root"]).resolve()
        logger.info("checking view=%s mask_root=%s xml_root=%s", view_name, mask_root, xml_root)
        for xml_path in sorted(xml_root.glob("*.xml")):
            image_id = xml_path.stem
            mask_path = mask_root / f"{image_id}.png"
            total_images += 1
            if not mask_path.exists():
                logger.warning("missing mask view=%s image=%s", view_name, image_id)
                missing_rows.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "mask_path": str(mask_path),
                        "xml_path": str(xml_path),
                    }
                )
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                logger.warning("unreadable mask view=%s image=%s", view_name, image_id)
                missing_rows.append(
                    {
                        "view": view_name,
                        "image_id": image_id,
                        "mask_path": str(mask_path),
                        "xml_path": str(xml_path),
                    }
                )
                continue
            if len(mask.shape) != 2:
                raise ValueError(f"Expected single-channel mask: {mask_path}")

            bbox_union, bbox_count = _bbox_union_mask(mask.shape, xml_path)
            mask_binary = (mask > 0).astype(np.uint8)
            outside_binary = ((mask_binary > 0) & (bbox_union == 0)).astype(np.uint8)

            mask_pixels = int(np.count_nonzero(mask_binary))
            outside_pixels = int(np.count_nonzero(outside_binary))
            component_count, components = _outside_components(outside_binary)

            total_mask_pixels += mask_pixels
            total_outside_pixels += outside_pixels

            if outside_pixels > 0 and not allowed_outside:
                images_with_outside += 1
                logger.warning(
                    "outside pixels view=%s image=%s outside_pixels=%s component_count=%s",
                    view_name,
                    image_id,
                    outside_pixels,
                    component_count,
                )

            max_outside_distance_px = _distance_outside_bbox(mask_binary, bbox_union)
            row = {
                "view": view_name,
                "image_id": image_id,
                "bbox_count": bbox_count,
                "mask_path": str(mask_path),
                "xml_path": str(xml_path),
                "mask_pixels": mask_pixels,
                "outside_pixels": outside_pixels,
                "outside_fraction_of_mask": float(outside_pixels / mask_pixels) if mask_pixels > 0 else 0.0,
                "outside_component_count": component_count,
                "has_outside_pixels": outside_pixels > 0,
                "max_outside_distance_px": max_outside_distance_px,
            }
            if components:
                row.update(components[0])
                for component in components:
                    component_rows.append(
                        {
                            "view": view_name,
                            "image_id": image_id,
                            **component,
                        }
                    )
            else:
                row.update(
                    {
                        "component_index": None,
                        "component_x": None,
                        "component_y": None,
                        "component_width": 0,
                        "component_height": 0,
                        "component_area_px": 0,
                    }
                )
            image_rows.append(row)

    summary = {
        "total_images": total_images,
        "missing_masks": len(missing_rows),
        "images_with_outside_pixels": images_with_outside,
        "clean_images": total_images - len(missing_rows) - images_with_outside,
        "total_mask_pixels": total_mask_pixels,
        "total_outside_pixels": total_outside_pixels,
        "outside_fraction_global": float(total_outside_pixels / total_mask_pixels) if total_mask_pixels > 0 else 0.0,
        "max_outside_pixels_single_image": max((row["outside_pixels"] for row in image_rows), default=0),
        "max_outside_distance_px": max((row["max_outside_distance_px"] for row in image_rows), default=0),
        "allow_outside_bbox": allowed_outside,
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
    ws_components = wb.create_sheet("components")
    _write_sheet(ws_components, component_rows)
    ws_missing = wb.create_sheet("missing_masks")
    _write_sheet(ws_missing, missing_rows)
    wb.save(workbook_path)

    return {
        "summary": summary,
        "workbook_path": str(workbook_path),
        "image_count": len(image_rows),
        "component_count": len(component_rows),
    }
