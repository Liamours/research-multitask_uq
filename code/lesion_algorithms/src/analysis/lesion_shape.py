from __future__ import annotations

import copy
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook

from src.datasets.bs80k import parse_pascal_voc_xml


def _safe_div(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return float(num) / float(den)


def _label_value_for(label: str, label_value_map: dict[str, Any]) -> int:
    normalized = label.strip().lower()
    for key, value in label_value_map.items():
        if str(key).strip().lower() == normalized:
            return int(value)
    raise KeyError(f"Missing label mapping for bbox label: {label}")


def _largest_component(binary: np.ndarray) -> tuple[np.ndarray, int]:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    component_count = max(0, int(n_labels - 1))
    if component_count == 0:
        return np.zeros_like(binary, dtype=np.uint8), 0
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = (labels == largest).astype(np.uint8)
    return component, component_count


def _compute_metrics(binary: np.ndarray) -> dict[str, Any]:
    h, w = binary.shape
    area = int(np.count_nonzero(binary))
    if area == 0:
        return {
            "lesion_area_px": 0,
            "component_count": 0,
            "tight_x": None,
            "tight_y": None,
            "tight_width": 0,
            "tight_height": 0,
            "tight_area_px": 0,
            "perimeter_px": 0.0,
            "convex_hull_area_px": 0.0,
            "convex_hull_perimeter_px": 0.0,
            "solidity": 0.0,
            "circularity": 0.0,
            "compactness": 0.0,
            "rectangularity": 0.0,
            "rotated_rectangularity": 0.0,
            "convexity_ratio": 0.0,
            "roughness": 0.0,
            "equivalent_diameter_px": 0.0,
            "major_axis_length_px": 0.0,
            "minor_axis_length_px": 0.0,
            "eccentricity": 0.0,
            "orientation_deg": 0.0,
            "ellipse_fill_ratio": 0.0,
            "approx_vertices": 0,
            "border_touch_fraction": 0.0,
            "touches_left": False,
            "touches_right": False,
            "touches_top": False,
            "touches_bottom": False,
        }

    component, component_count = _largest_component(binary)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, bw, bh = cv2.boundingRect(contour)
    tight_area = int(bw * bh)

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    hull_perimeter = float(cv2.arcLength(hull, True))

    min_rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), angle = min_rect
    rotated_area = float(rw * rh)

    major_axis = 0.0
    minor_axis = 0.0
    orientation_deg = float(angle)
    ellipse_fill_ratio = 0.0
    eccentricity = 0.0
    if len(contour) >= 5:
        (_, _), (ew, eh), eangle = cv2.fitEllipse(contour)
        major_axis = float(max(ew, eh))
        minor_axis = float(min(ew, eh))
        orientation_deg = float(eangle)
        ellipse_area = math.pi * (ew / 2.0) * (eh / 2.0)
        ellipse_fill_ratio = _safe_div(area, ellipse_area)
        if major_axis > 0:
            eccentricity = math.sqrt(max(0.0, 1.0 - (minor_axis * minor_axis) / (major_axis * major_axis)))

    approx = cv2.approxPolyDP(contour, 0.02 * perimeter if perimeter > 0 else 0.0, True)

    border = np.concatenate(
        [component[0, :], component[-1, :], component[:, 0], component[:, -1]]
    )

    return {
        "lesion_area_px": area,
        "component_count": component_count,
        "tight_x": int(x),
        "tight_y": int(y),
        "tight_width": int(bw),
        "tight_height": int(bh),
        "tight_area_px": tight_area,
        "perimeter_px": perimeter,
        "convex_hull_area_px": hull_area,
        "convex_hull_perimeter_px": hull_perimeter,
        "solidity": _safe_div(contour_area, hull_area),
        "circularity": _safe_div(4.0 * math.pi * contour_area, perimeter * perimeter),
        "compactness": _safe_div(perimeter * perimeter, 4.0 * math.pi * contour_area),
        "rectangularity": _safe_div(contour_area, tight_area),
        "rotated_rectangularity": _safe_div(contour_area, rotated_area),
        "convexity_ratio": _safe_div(hull_perimeter, perimeter),
        "roughness": _safe_div(perimeter, 2.0 * math.sqrt(math.pi * contour_area)),
        "equivalent_diameter_px": math.sqrt(_safe_div(4.0 * contour_area, math.pi)),
        "major_axis_length_px": major_axis,
        "minor_axis_length_px": minor_axis,
        "eccentricity": eccentricity,
        "orientation_deg": orientation_deg,
        "ellipse_fill_ratio": ellipse_fill_ratio,
        "approx_vertices": int(len(approx)),
        "border_touch_fraction": float(np.mean(border > 0)),
        "touches_left": bool(np.any(component[:, 0] > 0)),
        "touches_right": bool(np.any(component[:, -1] > 0)),
        "touches_top": bool(np.any(component[0, :] > 0)),
        "touches_bottom": bool(np.any(component[-1, :] > 0)),
    }


def _iter_lesion_rows(
    config: dict[str, Any], logger
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rows: list[dict[str, Any]] = []
    missing_masks: list[dict[str, str]] = []
    label_value_map = config["dataset"]["label_value_map"]
    views = config["dataset"]["views"]
    for view_name, view_cfg in views.items():
        owner_root = Path(view_cfg["owner_root"]).resolve()
        class_root_cfg = view_cfg.get("class_root")
        class_root = Path(class_root_cfg).resolve() if class_root_cfg else None
        xml_root = Path(view_cfg["xml_root"]).resolve()
        logger.info(
            "analyzing view=%s owner_root=%s class_root=%s xml_root=%s",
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
                missing_masks.append({"view": view_name, "image_id": image_id, "owner_path": str(owner_path)})
                continue
            owner_map = cv2.imread(str(owner_path), cv2.IMREAD_UNCHANGED)
            if owner_map is None:
                logger.warning("unreadable owner map view=%s image=%s", view_name, image_id)
                missing_masks.append({"view": view_name, "image_id": image_id, "owner_path": str(owner_path)})
                continue
            if len(owner_map.shape) != 2:
                raise ValueError(f"Expected single-channel owner map: {owner_path}")

            bboxes = parse_pascal_voc_xml(xml_path)
            for bbox_index, bbox in enumerate(bboxes):
                owner_id = bbox_index + 1
                label_value = _label_value_for(bbox.label, label_value_map)
                binary = (owner_map == owner_id).astype(np.uint8)
                metrics = _compute_metrics(binary)
                row = {
                    "view": view_name,
                    "image_id": image_id,
                    "lesion_id": f"{view_name}_{image_id}_{bbox_index}",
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
                    "bbox_aspect_ratio": _safe_div(bbox.width, bbox.height),
                    "bbox_center_x": (bbox.xmin + bbox.xmax) / 2.0,
                    "bbox_center_y": (bbox.ymin + bbox.ymax) / 2.0,
                }
                row.update(metrics)
                row["bbox_fill_ratio"] = _safe_div(row["lesion_area_px"], bbox.area)
                row["empty_mask"] = row["lesion_area_px"] == 0
                row["multi_component"] = row["component_count"] > 1
                rows.append(row)
    return rows, missing_masks


def _round_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    if isinstance(value, float):
        return round(value, 6)
    return value


def _build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    summary["total_lesions"] = len(rows)
    summary["total_images"] = len({(row["view"], row["image_id"]) for row in rows})
    summary["empty_lesions"] = sum(1 for row in rows if row["empty_mask"])
    summary["multi_component_lesions"] = sum(1 for row in rows if row["multi_component"])
    summary["labels"] = dict(Counter(row["bbox_label"] for row in rows))
    summary["views"] = dict(Counter(row["view"] for row in rows))
    numeric_keys = [
        "lesion_area_px",
        "bbox_fill_ratio",
        "solidity",
        "circularity",
        "rectangularity",
        "rotated_rectangularity",
        "convexity_ratio",
        "roughness",
        "ellipse_fill_ratio",
        "eccentricity",
        "component_count",
    ]
    for key in numeric_keys:
        values = [float(row[key]) for row in rows]
        if not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        summary[f"{key}_mean"] = float(arr.mean())
        summary[f"{key}_median"] = float(np.median(arr))
        summary[f"{key}_std"] = float(arr.std())
        summary[f"{key}_min"] = float(arr.min())
        summary[f"{key}_max"] = float(arr.max())
    return summary


def _group_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["view"], row["bbox_label"])
        groups.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for (view, label), group_rows in sorted(groups.items()):
        arr_area = np.asarray([row["lesion_area_px"] for row in group_rows], dtype=np.float64)
        arr_fill = np.asarray([row["bbox_fill_ratio"] for row in group_rows], dtype=np.float64)
        arr_boxy = np.asarray([row["rotated_rectangularity"] for row in group_rows], dtype=np.float64)
        arr_curved = np.asarray([row["circularity"] for row in group_rows], dtype=np.float64)
        arr_solidity = np.asarray([row["solidity"] for row in group_rows], dtype=np.float64)
        output.append(
            {
                "view": view,
                "bbox_label": label,
                "lesion_count": len(group_rows),
                "empty_lesions": sum(1 for row in group_rows if row["empty_mask"]),
                "multi_component_lesions": sum(1 for row in group_rows if row["multi_component"]),
                "mean_area_px": float(arr_area.mean()),
                "median_area_px": float(np.median(arr_area)),
                "mean_bbox_fill_ratio": float(arr_fill.mean()),
                "mean_boxiness": float(arr_boxy.mean()),
                "mean_curvedness": float(arr_curved.mean()),
                "mean_solidity": float(arr_solidity.mean()),
            }
        )
    return output


def _issue_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for row in rows:
        flags = []
        if row["empty_mask"]:
            flags.append("empty_mask")
        if row["multi_component"]:
            flags.append("multi_component")
        if row["bbox_fill_ratio"] >= 0.95:
            flags.append("near_full_bbox_fill")
        if row["bbox_fill_ratio"] <= 0.05 and not row["empty_mask"]:
            flags.append("tiny_fill")
        if row["border_touch_fraction"] >= 0.5:
            flags.append("high_border_touch")
        if flags:
            issue = copy.deepcopy(row)
            issue["flags"] = ", ".join(flags)
            issues.append(issue)
    return issues


def _write_sheet(ws, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    ws.append(headers)
    for row in rows:
        ws.append([_round_value(row.get(header)) for header in headers])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def write_analysis_workbook(
    save_path: str | Path,
    lesion_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    grouped_rows: list[dict[str, Any]],
    issue_rows: list[dict[str, Any]],
    missing_masks: list[dict[str, Any]],
) -> str:
    save_path = Path(save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "summary"
    summary_rows = [{"metric": key, "value": value} for key, value in summary.items()]
    _write_sheet(ws_summary, summary_rows)

    ws_grouped = wb.create_sheet("group_summary")
    _write_sheet(ws_grouped, grouped_rows)

    ws_lesions = wb.create_sheet("lesions")
    _write_sheet(ws_lesions, lesion_rows)

    ws_issues = wb.create_sheet("issues")
    _write_sheet(ws_issues, issue_rows)

    ws_missing = wb.create_sheet("missing_masks")
    _write_sheet(ws_missing, missing_masks)

    wb.save(save_path)
    return str(save_path)


def analyze_from_config(config: dict[str, Any], logger) -> dict[str, Any]:
    lesion_rows, missing_masks = _iter_lesion_rows(config, logger)
    summary = _build_summary(lesion_rows)
    summary["missing_mask_images"] = len(missing_masks)
    grouped_rows = _group_summary(lesion_rows)
    issues = _issue_rows(lesion_rows)

    output_root = Path(config["output"]["save_dir"]).resolve()
    workbook_path = output_root / config["output"]["excel_name"]
    workbook_path_str = write_analysis_workbook(
        workbook_path,
        lesion_rows=lesion_rows,
        summary=summary,
        grouped_rows=grouped_rows,
        issue_rows=issues,
        missing_masks=missing_masks,
    )
    return {
        "workbook_path": workbook_path_str,
        "summary": summary,
        "group_summary_count": len(grouped_rows),
        "lesion_count": len(lesion_rows),
        "issue_count": len(issues),
    }
