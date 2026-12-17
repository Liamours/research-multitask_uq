"""Render evidence panels for cases changed by the completed nnunet_multihead LGUQ run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch


from wbbs_lguq.evaluation.wbbs_filtering import (  # noqa: E402
    _read_selected_ground_truth,
    load_wbbs_split_cases,
)
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.integrations.nnunet_wbbs import (  # noqa: E402
    WBBSLesionAdapter,
    WBBSUQRunner,
    load_wbbs_nnunet_model,
    prepare_wbbs_png_pair,
    stride_multiple_from_plans,
)
from wbbs_lguq.postprocess.regions import connected_components_2d  # noqa: E402
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


RAW_DATASET = NNUNET_LESION_BONE_DATASET
LGUQ_ROOT = WBBS_FILTERING / "nnunet_multihead" / "lguq"
BENIGN_GREEN = np.array((38, 154, 88), dtype=np.uint8)
ABNORMAL_RED = np.array((220, 52, 68), dtype=np.uint8)
SERIF_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    Path("/usr/share/fonts/opentype/urw-base35/NimbusRoman-Regular.otf"),
)
OVERLAY_ALPHA = 0.40


def _load_header_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in SERIF_FONT_CANDIDATES:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _load_changed_records(
    path: Path,
    count: int,
    selection: str,
    case_id: str | None = None,
) -> list[dict[str, object]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def rank(record: dict[str, object]) -> tuple[int, int, str]:
        regions = record["regions"]
        removed = [region for region in regions if not bool(region["kept"])]
        false_positive_area = sum(
            int(region["area"])
            for region in removed
            if int(region["ground_truth_overlap_pixels"]) == 0
        )
        true_positive_overlap = sum(
            int(region["ground_truth_overlap_pixels"])
            for region in removed
            if int(region["ground_truth_overlap_pixels"]) > 0
        )
        selected = false_positive_area if selection == "false_positive" else true_positive_overlap
        return (selected, sum(int(region["area"]) for region in removed), str(record["case_id"]))

    if selection not in {"false_positive", "true_positive"}:
        raise ValueError("selection must be 'false_positive' or 'true_positive'.")
    changed = [record for record in records if rank(record)[0] > 0]
    if case_id is not None:
        changed = [record for record in changed if str(record["case_id"]) == case_id]
        if not changed:
            raise ValueError(
                f"No {selection}-removed region was found for requested case {case_id}."
            )
        return changed
    return sorted(changed, key=rank, reverse=True)[:count]


def _filtered_mask_from_record(raw_mask: torch.Tensor, record: dict[str, object]) -> torch.Tensor:
    expected = {int(region["region_id"]): region for region in record["regions"]}
    regions = connected_components_2d(raw_mask, connectivity=8)
    if {region.region_id for region in regions} != set(expected):
        raise ValueError(f"Region IDs changed while recreating {record['case_id']}.")
    filtered = torch.zeros_like(raw_mask, dtype=torch.bool)
    for region in regions:
        stored = expected[region.region_id]
        if region.area != int(stored["area"]):
            raise ValueError(f"Region area changed while recreating {record['case_id']}.")
        if bool(stored["kept"]):
            filtered |= region.mask
    return filtered


def _focus_bounds(changed: torch.Tensor) -> tuple[slice, slice]:
    coordinates = torch.nonzero(changed, as_tuple=False)
    if not len(coordinates):
        raise ValueError("An LGUQ example must contain changed prediction pixels.")
    height, width = changed.shape
    y0, x0 = coordinates.min(dim=0).values.tolist()
    y1, x1 = coordinates.max(dim=0).values.tolist()
    minimum_size, padding = 96, 20
    center_y, center_x = (y0 + y1) // 2, (x0 + x1) // 2
    crop_h = max(minimum_size, y1 - y0 + 1 + 2 * padding)
    crop_w = max(minimum_size, x1 - x0 + 1 + 2 * padding)
    crop_h, crop_w = min(crop_h, height), min(crop_w, width)
    top = max(0, min(height - crop_h, center_y - crop_h // 2))
    left = max(0, min(width - crop_w, center_x - crop_w // 2))
    return slice(top, top + crop_h), slice(left, left + crop_w)


def _read_raw_scan(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        # Invert the contrast-enhanced raw scan before drawing the lesion overlays.
        raw = ImageOps.autocontrast(image.convert("L"), cutoff=1)
        return np.asarray(ImageOps.invert(raw), dtype=np.uint8).copy()


def _read_full_ground_truth(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8).copy()


def _overlay(
    raw_scan: np.ndarray,
    rows: slice,
    columns: slice,
    layers: tuple[tuple[np.ndarray, np.ndarray], ...],
) -> Image.Image:
    """Overlay only labelled/predicted lesion pixels on the raw WBS scan."""
    crop = raw_scan[rows, columns]
    output = np.repeat(crop[..., None], 3, axis=2).astype(np.float32)
    for mask, color in layers:
        crop_mask = mask[rows, columns]
        output[crop_mask] = (
            (1.0 - OVERLAY_ALPHA) * output[crop_mask]
            + OVERLAY_ALPHA * color.astype(np.float32)
        )
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8), mode="RGB")


def _panel(title: str, rendered: Image.Image) -> Image.Image:
    scale = max(1, round(360 / rendered.height))
    rendered = rendered.resize((rendered.width * scale, rendered.height * scale), Image.Resampling.NEAREST)
    header_height = 34
    panel = Image.new("RGB", (rendered.width, rendered.height + header_height), "white")
    panel.paste(rendered, (0, header_height))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 9), title, fill="black", font=_load_header_font(18))
    return panel


def _write_panel(
    *,
    destination: Path,
    case_id: str,
    raw_scan: np.ndarray,
    full_ground_truth: np.ndarray,
    raw_prediction: torch.Tensor,
    filtered_prediction: torch.Tensor,
    lesion_target: str,
) -> None:
    rows, columns = _focus_bounds(raw_prediction & ~filtered_prediction)
    target_color = BENIGN_GREEN if lesion_target == "benign" else ABNORMAL_RED
    raw_mask = raw_prediction.detach().to(device="cpu", dtype=torch.bool).numpy()
    filtered_mask = filtered_prediction.detach().to(device="cpu", dtype=torch.bool).numpy()
    panels = (
        _panel(
            "1. Ground truth",
            _overlay(
                raw_scan,
                rows,
                columns,
                ((full_ground_truth == 1, BENIGN_GREEN), (full_ground_truth == 2, ABNORMAL_RED)),
            ),
        ),
        _panel(
            "2. Raw prediction",
            _overlay(raw_scan, rows, columns, ((raw_mask, target_color),)),
        ),
        _panel(
            "3. After LGUQ",
            _overlay(raw_scan, rows, columns, ((filtered_mask, target_color),)),
        ),
    )
    gap = 12
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = max(panel.height for panel in panels)
    output = Image.new("RGB", (width, height), "white")
    offset = 0
    for panel in panels:
        output.paste(panel, (offset, 0))
        offset += panel.width + gap
    output.save(destination / f"{case_id}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--view", choices=("anterior", "posterior"), default="anterior")
    parser.add_argument("--lesion-target", choices=("any", "benign", "malignant"), default="malignant")
    parser.add_argument("--selection", choices=("false_positive", "true_positive"), default="false_positive")
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--count", type=int, default=3)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)
    if args.count <= 0:
        raise ValueError("count must be positive.")

    run_directory = LGUQ_ROOT / args.split / args.view / args.lesion_target
    selected = _load_changed_records(
        run_directory / "filtered_records.jsonl",
        args.count,
        args.selection,
        args.case_id,
    )
    if len(selected) < args.count:
        raise ValueError(f"Only found {len(selected)} changed records for {run_directory}.")
    output_directory = run_directory / f"visuals_{args.selection}_removed"
    output_directory.mkdir(parents=True, exist_ok=True)

    cases = {case.case_id: case for case in load_wbbs_split_cases(RAW_DATASET, args.split)}
    spec = get_wbbs_model_spec("nnunet_multihead")
    model = load_wbbs_nnunet_model(spec, device=args.device)
    stride = stride_multiple_from_plans(spec.plans_path)
    manifest: list[dict[str, object]] = []

    for record in selected:
        case_id = str(record["case_id"])
        case = cases[case_id]
        prepared = prepare_wbbs_png_pair(
            case.anterior_image,
            case.posterior_image,
            stride_multiple=stride,
        ).to(args.device)
        adapter = WBBSLesionAdapter(
            model,
            args.view,
            args.lesion_target,
            crop_hw=prepared.original_hw,
        )
        raw_prediction = WBBSUQRunner(adapter).predict(prepared.image).mask.cpu()
        label_path = case.anterior_label if args.view == "anterior" else case.posterior_label
        image_path = case.anterior_image if args.view == "anterior" else case.posterior_image
        ground_truth = _read_selected_ground_truth(label_path, args.lesion_target).cpu()
        full_ground_truth = _read_full_ground_truth(label_path)
        raw_scan = _read_raw_scan(image_path)
        if tuple(ground_truth.shape) != tuple(raw_prediction.shape):
            raise ValueError(f"Ground truth does not align for {case_id}.")
        if full_ground_truth.shape != tuple(raw_prediction.shape) or raw_scan.shape != tuple(raw_prediction.shape):
            raise ValueError(f"Raw scan or full ground truth does not align for {case_id}.")
        filtered_prediction = _filtered_mask_from_record(raw_prediction, record)
        _write_panel(
            destination=output_directory,
            case_id=case_id,
            raw_scan=raw_scan,
            full_ground_truth=full_ground_truth,
            raw_prediction=raw_prediction,
            filtered_prediction=filtered_prediction,
            lesion_target=args.lesion_target,
        )
        removed = [region for region in record["regions"] if not bool(region["kept"])]
        manifest.append(
            {
                "case_id": case_id,
                "removed_regions": len(removed),
                "removed_pixels": sum(int(region["area"]) for region in removed),
                "removed_ground_truth_overlap_pixels": sum(
                    int(region["ground_truth_overlap_pixels"]) for region in removed
                ),
                "selection": args.selection,
                "image": str(output_directory / f"{case_id}.png"),
            }
        )
    (output_directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(output_directory)


if __name__ == "__main__":
    main()
