from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.datasets.bs80k import parse_pascal_voc_xml


def backfill_from_config(config: dict[str, Any], logger) -> dict[str, Any]:
    written: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for view_name, view_cfg in config["dataset"]["views"].items():
        image_root = Path(view_cfg["image_root"]).resolve()
        xml_root = Path(view_cfg["xml_root"]).resolve()
        mask_root = Path(view_cfg["mask_root"]).resolve()
        mask_root.mkdir(parents=True, exist_ok=True)
        logger.info("backfill view=%s image_root=%s xml_root=%s mask_root=%s", view_name, image_root, xml_root, mask_root)

        for xml_path in sorted(xml_root.glob("*.xml")):
            image_id = xml_path.stem
            image_path = image_root / f"{image_id}.jpg"
            mask_path = mask_root / f"{image_id}.png"
            bboxes = parse_pascal_voc_xml(xml_path)
            if bboxes:
                skipped.append({"view": view_name, "image_id": image_id, "reason": "has_bboxes"})
                continue
            if mask_path.exists():
                skipped.append({"view": view_name, "image_id": image_id, "reason": "mask_exists"})
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                skipped.append({"view": view_name, "image_id": image_id, "reason": "missing_image"})
                logger.warning("cannot read image for backfill view=%s image=%s", view_name, image_id)
                continue
            empty_mask = np.zeros_like(image, dtype=np.uint8)
            ok = cv2.imwrite(str(mask_path), empty_mask)
            if not ok:
                raise OSError(f"Cannot write image: {mask_path}")
            written.append(
                {
                    "view": view_name,
                    "image_id": image_id,
                    "mask_path": str(mask_path),
                    "height": int(image.shape[0]),
                    "width": int(image.shape[1]),
                }
            )
            logger.info("wrote empty mask view=%s image=%s", view_name, image_id)

    summary = {
        "written_empty_masks": len(written),
        "skipped": len(skipped),
    }
    return {
        "summary": summary,
        "written": written,
        "skipped_rows": skipped,
    }
