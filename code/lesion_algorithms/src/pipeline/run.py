from __future__ import annotations

import copy
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

from src.algorithms.thresholding import AlgorithmResult
from src.algorithms import ALGORITHMS
from src.datasets.bbox import BBox
from src.datasets.bs80k import iter_bs80k_samples
from src.io.masks import (
    apply_label_map,
    apply_label_value,
    colorize_mask,
    place_roi_mask,
    write_image,
)
from src.logs.runtime import create_logger
from src.metadata.writer import write_metadata
from src.pipeline.postprocess import to_blob
from src.pipeline.validation import (
    compute_bbox_coverage,
    compute_border_touch_fraction,
    compute_component_count,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _run_algorithm(image, bbox, algorithm_name: str, params: dict[str, Any]) -> AlgorithmResult:
    algorithm = ALGORITHMS[algorithm_name]
    return algorithm(image, bbox, params)


def _resolve_owner_contract(
    owner_map: np.ndarray,
    bbox_specs: list[dict[str, Any]],
) -> dict[str, int]:
    fixed_empty = 0
    fixed_multi = 0
    for _pass_index in range(3):
        changed = False
        for spec in bbox_specs:
            bbox: BBox = spec["bbox"]
            owner_id = int(spec["owner_id"])
            fallback_roi = spec["fallback_roi"]
            roi = owner_map[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax]
            binary = (roi == owner_id).astype("uint8")
            component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            component_count -= 1

            if component_count <= 0:
                if fallback_roi is not None and fallback_roi.shape == roi.shape and fallback_roi.max() > 0:
                    roi[fallback_roi > 0] = owner_id
                    fixed_empty += 1
                    changed = True
                continue

            if component_count > 1:
                keep_binary = _bbox_iou_single_component(binary)
                remove_binary = (binary > 0) & (keep_binary == 0)
                if np.any(remove_binary):
                    roi[remove_binary] = 0
                    fixed_multi += 1
                    changed = True
        if not changed:
            break

    return {
        "fixed_empty_bboxes": fixed_empty,
        "fixed_multi_patch_bboxes": fixed_multi,
    }


def _bbox_iou_single_component(binary: np.ndarray) -> np.ndarray:
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    component_count -= 1
    if component_count <= 1:
        return (binary > 0).astype(np.uint8)

    bbox_mask = np.ones(binary.shape, dtype=np.uint8)
    best_label = 0
    best_iou = -1.0
    best_intersection = -1
    best_area = -1
    bbox_area = int(np.count_nonzero(bbox_mask))
    for label_id in range(1, int(component_count) + 1):
        component = labels == label_id
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        intersection = int(np.count_nonzero(component))
        union = int(area + bbox_area - intersection)
        iou = float(intersection) / float(union) if union > 0 else 0.0
        if (
            iou > best_iou
            or (iou == best_iou and intersection > best_intersection)
            or (iou == best_iou and intersection == best_intersection and area > best_area)
        ):
            best_label = label_id
            best_iou = iou
            best_intersection = intersection
            best_area = area
    return (labels == best_label).astype(np.uint8)


def _build_owner_map(
    image_shape: tuple[int, int],
    bbox_specs: list[dict[str, Any]],
) -> np.ndarray:
    if not bbox_specs:
        return np.zeros(image_shape, dtype=np.uint16)

    owner_map = np.zeros(image_shape, dtype=np.uint16)
    best_inside = np.zeros(image_shape, dtype=np.uint8)
    best_support = np.full(image_shape, -1.0, dtype=np.float32)
    best_dist = np.full(image_shape, np.inf, dtype=np.float32)
    best_bbox_index = np.full(image_shape, np.iinfo(np.int32).max, dtype=np.int32)

    for spec in bbox_specs:
        bbox: BBox = spec["bbox"]
        owner_id = int(spec["owner_id"])
        bbox_index = int(spec["bbox_index"])
        candidate_binary = spec["full_binary"] > 0
        if not np.any(candidate_binary):
            continue

        cy = (bbox.ymin + bbox.ymax - 1) / 2.0
        cx = (bbox.xmin + bbox.xmax - 1) / 2.0
        ys, xs = np.where(candidate_binary)
        distances = (xs.astype(np.float32) - cx) ** 2 + (ys.astype(np.float32) - cy) ** 2
        support = 1.0 / (1.0 + np.sqrt(distances))
        inside = (
            (ys >= bbox.ymin)
            & (ys < bbox.ymax)
            & (xs >= bbox.xmin)
            & (xs < bbox.xmax)
        ).astype(np.uint8)

        cur_inside = best_inside[ys, xs]
        cur_support = best_support[ys, xs]
        cur_dist = best_dist[ys, xs]
        cur_bbox_index = best_bbox_index[ys, xs]

        replace = inside > cur_inside
        replace |= (
            (inside == cur_inside)
            & (support > cur_support)
        )
        replace |= (
            (inside == cur_inside)
            & np.isclose(support, cur_support)
            & (distances < cur_dist)
        )
        replace |= (
            (inside == cur_inside)
            & np.isclose(support, cur_support)
            & np.isclose(distances, cur_dist)
            & (bbox_index < cur_bbox_index)
        )

        if not np.any(replace):
            continue

        replace_y = ys[replace]
        replace_x = xs[replace]
        owner_map[replace_y, replace_x] = owner_id
        best_inside[replace_y, replace_x] = inside[replace]
        best_support[replace_y, replace_x] = support[replace]
        best_dist[replace_y, replace_x] = distances[replace]
        best_bbox_index[replace_y, replace_x] = bbox_index

    return owner_map


def _owner_to_class_mask(
    owner_map: np.ndarray,
    bbox_specs: list[dict[str, Any]],
) -> np.ndarray:
    final_mask = np.zeros(owner_map.shape, dtype=np.uint8)
    for spec in bbox_specs:
        owner_id = int(spec["owner_id"])
        label_value = int(spec["label_value"])
        final_mask[owner_map == owner_id] = label_value
    return final_mask


def _finalize_owner_map(
    owner_map: np.ndarray,
    bbox_specs: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[str, int]]:
    final_owner_map = owner_map.copy()
    fixed_empty = 0
    fixed_multi = 0

    for spec in bbox_specs:
        bbox: BBox = spec["bbox"]
        owner_id = int(spec["owner_id"])
        fallback_roi = (spec["fallback_roi"] > 0).astype(np.uint8)
        owner_roi = final_owner_map[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax]
        binary = (owner_roi == owner_id).astype(np.uint8)
        original_count, _, _, _ = cv2.connectedComponentsWithStats(binary, 8)
        original_count -= 1

        if original_count <= 0:
            binary = fallback_roi.copy()
            fixed_empty += 1
        elif original_count > 1:
            binary = _bbox_iou_single_component(binary)
            fixed_multi += 1

        if not np.any(binary):
            binary = fallback_roi.copy()
            fixed_empty += 1

        final_roi = final_owner_map[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax]
        final_roi[final_roi == owner_id] = 0
        final_roi[binary > 0] = owner_id

    contract_stats = _resolve_owner_contract(final_owner_map, bbox_specs)
    return final_owner_map, {
        "fixed_empty_bboxes": fixed_empty + contract_stats["fixed_empty_bboxes"],
        "fixed_multi_patch_bboxes": fixed_multi + contract_stats["fixed_multi_patch_bboxes"],
    }


def _validate_config(config: dict[str, Any]) -> None:
    required_top = ["run_name", "dataset", "algorithm", "output", "logging", "metadata"]
    for key in required_top:
        if key not in config:
            raise KeyError(f"Missing required config section: {key}")

    dataset_cfg = config["dataset"]
    algorithm_cfg = config["algorithm"]
    output_cfg = config["output"]
    logging_cfg = config["logging"]
    metadata_cfg = config["metadata"]

    if dataset_cfg.get("name") != "bs80k":
        raise ValueError("Current scaffold only supports dataset.name='bs80k'.")
    if dataset_cfg.get("image_mode") != "grayscale":
        raise ValueError("Current scaffold only supports dataset.image_mode='grayscale'.")
    if dataset_cfg.get("annotation_format") != "pascal_voc_xml":
        raise ValueError(
            "Current scaffold only supports dataset.annotation_format='pascal_voc_xml'."
        )

    if algorithm_cfg["name"] not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm: {algorithm_cfg['name']}")

    input_root = Path(dataset_cfg["input_root"]).resolve()
    annotation_root = Path(dataset_cfg["annotation_root"]).resolve()
    output_root = Path(output_cfg["save_dir"]).resolve()
    if "owner_save_dir" not in output_cfg:
        raise KeyError("output.owner_save_dir is required.")
    owner_output_root = Path(output_cfg["owner_save_dir"]).resolve()
    log_root = Path(logging_cfg["save_dir"]).resolve()
    metadata_root = Path(metadata_cfg["save_dir"]).resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"Dataset input_root does not exist: {input_root}")
    if not annotation_root.exists():
        raise FileNotFoundError(f"Dataset annotation_root does not exist: {annotation_root}")
    if input_root == annotation_root:
        # valid in BS80K raw layout only if xmls are in a subfolder; exact equality is suspicious
        raise ValueError("dataset.input_root and dataset.annotation_root should not be identical.")
    if output_cfg.get("save_color", False):
        color_map = output_cfg.get("color_map", {})
        label_value_map = output_cfg.get("label_value_map")
        if label_value_map:
            required_values = {str(int(value)) for value in label_value_map.values()}
        else:
            required_values = {str(int(output_cfg.get("bbox_label_value", 255)))}
        for label_value in required_values:
            if label_value not in color_map:
                raise KeyError(
                    f"output.color_map must contain a color entry for label value={label_value}"
                )

    output_root.mkdir(parents=True, exist_ok=True)
    owner_output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    metadata_root.mkdir(parents=True, exist_ok=True)
    owner_dtype = str(output_cfg.get("owner_dtype", "uint16")).lower()
    if owner_dtype != "uint16":
        raise ValueError("output.owner_dtype must be 'uint16'.")


def run_from_config(config: dict[str, Any]) -> dict[str, Any]:
    _validate_config(config)
    run_name = str(config["run_name"])
    logger, log_path = create_logger(
        "wbbs_lesion",
        config["logging"]["save_dir"],
        run_name,
        level=str(config["logging"].get("level", "INFO")),
    )

    dataset_cfg = config["dataset"]
    algorithm_cfg = config["algorithm"]
    output_cfg = config["output"]
    postprocess_cfg = config.get("postprocess", {})
    validation_cfg = config.get("validation", {})
    metadata_cfg = config["metadata"]

    output_root = Path(output_cfg["save_dir"]).resolve()
    owner_output_root = Path(output_cfg["owner_save_dir"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    owner_output_root.mkdir(parents=True, exist_ok=True)

    run_metadata: dict[str, Any] = {
        "run_name": run_name,
        "timestamp_utc": _utc_now(),
        "config_path": config.get("_config_path"),
        "dataset": copy.deepcopy(dataset_cfg),
        "algorithm": copy.deepcopy(algorithm_cfg),
        "output": copy.deepcopy(output_cfg),
        "postprocess": copy.deepcopy(postprocess_cfg),
        "validation": copy.deepcopy(validation_cfg),
        "owner_map_enabled": bool(output_cfg.get("write_owner_map", True)),
        "owner_id_policy": "bbox_index_plus_one",
        "overlap_policy": "inside_then_support_then_center_distance_then_lower_bbox_index",
        "log_path": log_path,
        "metadata_save_dir": str(Path(metadata_cfg["save_dir"]).resolve()),
        "status": "running",
        "images_processed": 0,
        "bboxes_processed": 0,
        "output_files": [],
        "owner_output_files": [],
        "records": [],
    }

    metadata_path = None
    try:
        logger.info("run start")
        logger.info("config=%s", config.get("_config_path"))
        logger.info("dataset=%s algorithm=%s", dataset_cfg.get("name"), algorithm_cfg["name"])

        samples = iter_bs80k_samples(
            image_dir=dataset_cfg["input_root"],
            xml_dir=dataset_cfg["annotation_root"],
            label_filter=dataset_cfg.get("label_filter"),
        )

        for sample in tqdm(samples, desc=run_name, unit="img"):
            run_metadata["images_processed"] += 1
            expected_width = output_cfg.get("expected_width")
            expected_height = output_cfg.get("expected_height")
            if expected_width is not None and sample.image.shape[1] != int(expected_width):
                raise ValueError(
                    f"Unexpected image width for {sample.image_id}: {sample.image.shape[1]}"
                )
            if expected_height is not None and sample.image.shape[0] != int(expected_height):
                raise ValueError(
                    f"Unexpected image height for {sample.image_id}: {sample.image.shape[0]}"
                )
            bbox_specs: list[dict[str, Any]] = []
            for bbox_index, bbox in enumerate(sample.bboxes):
                result = _run_algorithm(
                    sample.image,
                    bbox,
                    algorithm_name=algorithm_cfg["name"],
                    params=algorithm_cfg.get("params", {}),
                )
                roi_mask = result.roi_mask
                if postprocess_cfg.get("to_blob", False):
                    roi_mask = to_blob(roi_mask, postprocess_cfg.get("blob_params", {}))
                write_bbox = result.write_bbox or bbox
                write_mask = result.write_mask if result.write_mask is not None else roi_mask
                full_mask = place_roi_mask(sample.image.shape, write_bbox, write_mask)
                full_binary = (full_mask > 0).astype(np.uint8)
                label_value_map = output_cfg.get("label_value_map")
                if label_value_map:
                    labeled_mask = apply_label_map(full_mask, bbox.label, label_value_map)
                    applied_label_value = int(labeled_mask.max()) if labeled_mask.max() > 0 else 0
                else:
                    applied_label_value = int(output_cfg.get("bbox_label_value", 255))
                    labeled_mask = apply_label_value(full_mask, applied_label_value)
                fallback_roi = (roi_mask > 0).astype(np.uint8) if applied_label_value > 0 else None
                bbox_specs.append(
                    {
                        "bbox_index": len(bbox_specs),
                        "owner_id": len(bbox_specs) + 1,
                        "bbox": bbox,
                        "label_value": applied_label_value,
                        "fallback_roi": fallback_roi,
                        "full_mask": labeled_mask,
                        "full_binary": full_binary,
                    }
                )

                component_count = compute_component_count(roi_mask)
                coverage = compute_bbox_coverage(roi_mask, bbox)
                border_touch_fraction = compute_border_touch_fraction(roi_mask)
                expected_components = validation_cfg.get("expected_components_per_bbox")

                record = {
                    "image_id": sample.image_id,
                    "bbox_index": bbox_index,
                    "bbox": {
                        "xmin": bbox.xmin,
                        "ymin": bbox.ymin,
                        "xmax": bbox.xmax,
                        "ymax": bbox.ymax,
                        "label": bbox.label,
                    },
                    "applied_label_value": applied_label_value,
                    "algorithm_details": result.details,
                    "write_bbox": {
                        "xmin": write_bbox.xmin,
                        "ymin": write_bbox.ymin,
                        "xmax": write_bbox.xmax,
                        "ymax": write_bbox.ymax,
                    },
                    "elapsed_ms": result.elapsed_ms,
                    "component_count": component_count,
                    "coverage": coverage,
                    "border_touch_fraction": border_touch_fraction,
                    "component_count_ok": (
                        None
                        if expected_components is None
                        else component_count == int(expected_components)
                    ),
                }
                run_metadata["records"].append(record)
                run_metadata["bboxes_processed"] += 1
                logger.info(
                    "image=%s bbox=%d algo=%s components=%d coverage=%.4f elapsed_ms=%.3f",
                    sample.image_id,
                    bbox_index,
                    algorithm_cfg["name"],
                    component_count,
                    coverage,
                    result.elapsed_ms,
                )

            if not bbox_specs:
                continue

            owner_map = _build_owner_map(sample.image.shape, bbox_specs)
            final_owner_map, contract_stats = _finalize_owner_map(owner_map, bbox_specs)
            final_mask = _owner_to_class_mask(final_owner_map, bbox_specs)
            logger.info(
                "image=%s contract_fix empty=%d multi=%d",
                sample.image_id,
                contract_stats["fixed_empty_bboxes"],
                contract_stats["fixed_multi_patch_bboxes"],
            )

            output_path = output_root / f"{sample.image_id}.png"
            write_image(str(output_path), final_mask)
            run_metadata["output_files"].append(str(output_path))
            logger.info("wrote mask=%s", output_path)

            if bool(output_cfg.get("write_owner_map", True)):
                owner_output_path = owner_output_root / f"{sample.image_id}.png"
                write_image(str(owner_output_path), final_owner_map.astype(np.uint16))
                run_metadata["owner_output_files"].append(str(owner_output_path))
                logger.info("wrote owner_map=%s", owner_output_path)

            if output_cfg.get("save_color", False):
                color_map = output_cfg.get("color_map", {})
                color_output = colorize_mask(final_mask, color_map)
                color_path = output_root / f"{sample.image_id}_color.png"
                write_image(str(color_path), color_output)
                run_metadata["output_files"].append(str(color_path))
                logger.info("wrote color_mask=%s", color_path)

        run_metadata["status"] = "complete"
    except Exception as exc:
        run_metadata["status"] = "failed"
        run_metadata["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        logger.exception("run failed")
        raise
    finally:
        metadata_path = write_metadata(metadata_cfg["save_dir"], run_name, run_metadata)
        logger.info("metadata=%s", metadata_path)

    return run_metadata
