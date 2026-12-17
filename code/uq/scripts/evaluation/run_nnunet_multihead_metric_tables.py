"""Write the requested validation/test metric tables after all A2 UQ maps exist."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Mapping

import numpy as np
from PIL import Image
import torch


from wbbs_lguq.evaluation.final_metrics import (  # noqa: E402
    BinaryPixelMetrics,
    class_matched_lesion_counts,
    external_style_binary_pixel_metrics,
    mean_binary_pixel_metrics,
    mean_metric,
    summarize_class_matched_lesions,
)
from wbbs_lguq.evaluation.pguq_pixels import PixelMapRecordStore  # noqa: E402
from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import (  # noqa: E402
    RunMetadata,
    load_wbbs_split_cases,
)
from wbbs_lguq.integrations import (  # noqa: E402
    get_wbbs_model_spec,
    load_wbbs_nnunet_model,
    prepare_wbbs_png_pair,
    stride_multiple_from_plans,
)
from wbbs_lguq.pguq import (  # noqa: E402
    PGUQPixelCalibration,
    filter_complete_pguq_pixels_with_calibration,
)
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


RAW_DATASET = NNUNET_LESION_BONE_DATASET
MODEL_ROOT = WBBS_FILTERING / "nnunet_multihead"
PGUQ_ROOT = MODEL_ROOT / "pguq"
COMBINED_ROOT = MODEL_ROOT / "lguq_then_pguq"
OUTPUT_ROOT = MODEL_ROOT / "metric_tables"
TARGETS = ("any", "benign", "malignant")
VIEWS = ("anterior", "posterior")
METHODS = ("baseline", "lguq_only", "pguq_only", "lguq_then_pguq")
BONE_LABELS = tuple(range(1, 13))


def _metadata(spec, split: str, view: str, lesion_target: str) -> RunMetadata:
    return RunMetadata(
        method="pguq",
        split=split,  # type: ignore[arg-type]
        model_name=spec.name,
        checkpoint_path=str(spec.checkpoint_path),
        plans_path=str(spec.plans_path),
        raw_dataset=str(RAW_DATASET),
        view=view,  # type: ignore[arg-type]
        lesion_target=lesion_target,  # type: ignore[arg-type]
        target_name="decoder.block_6",
        connectivity=8,
        pguq_region_reduction="pixel",
    )


def _load_calibration(path: Path) -> PGUQPixelCalibration:
    try:
        return PGUQPixelCalibration(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid frozen PGUQ calibration: {path}") from error


def _records(spec, root: Path, split: str, view: str, target: str):
    store = PixelMapRecordStore(root / split / view / target, _metadata(spec, split, view, target))
    records = {record.case_id: record for record in store.load()}
    if not records:
        raise RuntimeError(f"No pixel-map records in {store.run_directory}.")
    return records


def _outputs_ready() -> bool:
    required = [
        root / split / view / target / "summary.json"
        for root in (PGUQ_ROOT, COMBINED_ROOT)
        for split in ("val", "test")
        for view in VIEWS
        for target in TARGETS
    ]
    return all(path.is_file() for path in required)


def _wait_for_uq_outputs() -> None:
    while not _outputs_ready():
        log.info("WAIT complete_pguq_and_combined_outputs=0/1")
        time.sleep(60)


def _read_label(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image.convert("L"), dtype=np.uint8).copy())


def _write_mask(path: Path, mask: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.png")
    Image.fromarray(mask.detach().to(device="cpu", dtype=torch.uint8).numpy()).save(temporary)
    temporary.replace(path)


def _load_bone_prediction(path: Path) -> torch.Tensor:
    return _read_label(path)


def _bone_predictions(spec, split: str) -> dict[tuple[str, str], torch.Tensor]:
    """Cache direct-forward bone masks; lesion filtering never changes them."""
    destination = OUTPUT_ROOT / "bone_predictions" / split
    expected_metadata = {
        "model_name": spec.name,
        "checkpoint_path": str(spec.checkpoint_path),
        "preprocessing_policy": "native_size_direct_forward",
    }
    metadata_path = destination / "metadata.json"
    destination.mkdir(parents=True, exist_ok=True)
    if metadata_path.exists():
        if json.loads(metadata_path.read_text(encoding="utf-8")) != expected_metadata:
            raise RuntimeError("Bone-prediction cache metadata does not match the A2 run.")
    else:
        metadata_path.write_text(json.dumps(expected_metadata, indent=2, sort_keys=True), encoding="utf-8")

    cases = load_wbbs_split_cases(RAW_DATASET, split)  # type: ignore[arg-type]
    completed_ids = {
        case.case_id
        for case in cases
        if all((destination / view / f"{case.case_id}.png").is_file() for view in VIEWS)
    }
    progress = CaseProgressReporter(
        status_path=destination / "status.json",
        label=f"bone:{split}",
        total_cases=len(cases),
        completed_cases=len(completed_ids),
    )
    try:
        if len(completed_ids) != len(cases):
            model = load_wbbs_nnunet_model(spec, device="cuda")
            stride = stride_multiple_from_plans(spec.plans_path)
            for case in cases:
                if case.case_id in completed_ids:
                    continue
                progress.on_case_start(case.case_id, len(completed_ids), len(cases))
                prepared = prepare_wbbs_png_pair(
                    case.anterior_image,
                    case.posterior_image,
                    stride_multiple=stride,
                ).to("cuda")
                with torch.no_grad():
                    output = model(prepared.image)
                logits = output.get("bone") if isinstance(output, Mapping) else None
                if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != 26:
                    raise RuntimeError("A2 direct output must contain paired bone logits [1, 26, H, W].")
                height, width = prepared.original_hw
                for view, start in (("anterior", 0), ("posterior", 13)):
                    prediction = logits[:, start : start + 13].argmax(dim=1)[0, :height, :width]
                    _write_mask(destination / view / f"{case.case_id}.png", prediction)
                completed_ids.add(case.case_id)
                progress.on_case_complete(case.case_id, len(completed_ids), len(cases))
        progress.close(successful=True)
    except BaseException:
        progress.close(successful=False)
        raise
    return {
        (view, case.case_id): _load_bone_prediction(destination / view / f"{case.case_id}.png")
        for case in cases
        for view in VIEWS
    }


def _method_mask(method: str, pguq_record, combined_record, pguq_calibration, combined_calibration):
    if method == "baseline":
        return pguq_record.baseline_prediction_mask
    if method == "lguq_only":
        return combined_record.scored_mask
    if method == "pguq_only":
        return filter_complete_pguq_pixels_with_calibration(
            pguq_record.pixel_scores,
            pguq_record.scored_mask,
            pguq_calibration,
        ).filtered_mask
    if method == "lguq_then_pguq":
        return filter_complete_pguq_pixels_with_calibration(
            combined_record.pixel_scores,
            combined_record.scored_mask,
            combined_calibration,
        ).filtered_mask
    raise ValueError(f"Unknown reporting method: {method}")


def _metric_value(value) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _markdown_table(split: str, summary: dict[str, object]) -> str:
    columns = (
        "Method",
        "Lesion Dice overall",
        "Lesion Dice benign",
        "Lesion Dice malignant",
        "Bone Dice overall",
        "Bone Dice per label (1–12)",
        "Sensitivity",
        "Specificity",
        "Lesion-wise class-matched F1",
        "FROC localization fraction",
        "FROC FP/case",
    )
    lines = [f"## {split.title()} ({summary['case_count']} paired cases)", "", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for method in METHODS:
        values = summary["methods"][method]  # type: ignore[index]
        bone_by_label = "; ".join(
            f"{label}={_metric_value(values['bone']['by_label'][str(label)]['dice'])}"  # type: ignore[index]
            for label in BONE_LABELS
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    method.replace("_", " → ") if method == "lguq_then_pguq" else method,
                    _metric_value(values["lesion"]["overall"]["dice"]),  # type: ignore[index]
                    _metric_value(values["lesion"]["benign"]["dice"]),  # type: ignore[index]
                    _metric_value(values["lesion"]["malignant"]["dice"]),  # type: ignore[index]
                    _metric_value(values["bone"]["overall"]["dice"]),  # type: ignore[index]
                    bone_by_label,
                    _metric_value(values["lesion"]["overall"]["sensitivity"]),  # type: ignore[index]
                    _metric_value(values["lesion"]["overall"]["specificity"]),  # type: ignore[index]
                    _metric_value(values["lesionwise_class_matched"]["lesionwise_f1"]),  # type: ignore[index]
                    _metric_value(values["lesionwise_class_matched"]["froc"]["lesion_localization_fraction"]),  # type: ignore[index]
                    _metric_value(values["lesionwise_class_matched"]["froc"]["false_positives_per_case"]),  # type: ignore[index]
                )
            )
            + " |"
        )
    return "\n".join(lines)


def _evaluate_split(spec, split: str) -> dict[str, object]:
    cases = load_wbbs_split_cases(RAW_DATASET, split)  # type: ignore[arg-type]
    case_ids = {case.case_id for case in cases}
    pguq: dict[tuple[str, str], dict[str, object]] = {}
    combined: dict[tuple[str, str], dict[str, object]] = {}
    for view in VIEWS:
        for target in TARGETS:
            pguq_records = _records(spec, PGUQ_ROOT, split, view, target)
            combined_records = _records(spec, COMBINED_ROOT, split, view, target)
            if set(pguq_records) != case_ids or set(combined_records) != case_ids:
                raise RuntimeError(f"Incomplete maps for {split}/{view}/{target}.")
            pguq[(view, target)] = pguq_records
            combined[(view, target)] = combined_records
    pguq_calibrations = {
        (view, target): _load_calibration(PGUQ_ROOT / "val" / view / target / "calibration.json")
        for view in VIEWS
        for target in TARGETS
    }
    combined_calibrations = {
        (view, target): _load_calibration(COMBINED_ROOT / "val" / view / target / "calibration.json")
        for view in VIEWS
        for target in TARGETS
    }
    bone_predictions = _bone_predictions(spec, split)
    result: dict[str, object] = {"split": split, "case_count": len(cases), "methods": {}}
    for method in METHODS:
        lesion_values = {target: [] for target in TARGETS}
        lesion_counts = []
        bone_values = {label: [] for label in BONE_LABELS}
        for case in cases:
            for view, label_path in (
                ("anterior", case.anterior_label),
                ("posterior", case.posterior_label),
            ):
                lesion_gt = _read_label(label_path)
                method_masks = {
                    target: _method_mask(
                        method,
                        pguq[(view, target)][case.case_id],
                        combined[(view, target)][case.case_id],
                        pguq_calibrations[(view, target)],
                        combined_calibrations[(view, target)],
                    )
                    for target in TARGETS
                }
                lesion_values["any"].append(
                    external_style_binary_pixel_metrics(lesion_gt > 0, method_masks["any"])
                )
                for target, label in (("benign", 1), ("malignant", 2)):
                    lesion_values[target].append(
                        external_style_binary_pixel_metrics(lesion_gt == label, method_masks[target])
                    )
                    lesion_counts.append(
                        class_matched_lesion_counts(lesion_gt == label, method_masks[target])
                    )
                bone_gt = _read_label(
                    case.anterior_label.parent.parent / "bone" / case.anterior_label.name
                    if view == "anterior"
                    else case.posterior_label.parent.parent / "bone" / case.posterior_label.name
                )
                bone_prediction = bone_predictions[(view, case.case_id)]
                for label in BONE_LABELS:
                    bone_values[label].append(
                        external_style_binary_pixel_metrics(bone_gt == label, bone_prediction == label)
                    )
        bone_by_label = {
            str(label): mean_binary_pixel_metrics(bone_values[label]).to_dict() for label in BONE_LABELS
        }
        bone_overall = {
            metric: mean_metric(bone_by_label[str(label)][metric] for label in BONE_LABELS)
            for metric in ("dice", "sensitivity", "specificity")
        }
        result["methods"][method] = {
            "lesion": {
                "overall": mean_binary_pixel_metrics(lesion_values["any"]).to_dict(),
                "benign": mean_binary_pixel_metrics(lesion_values["benign"]).to_dict(),
                "malignant": mean_binary_pixel_metrics(lesion_values["malignant"]).to_dict(),
            },
            "bone": {"overall": bone_overall, "by_label": bone_by_label},
            "lesionwise_class_matched": summarize_class_matched_lesions(
                lesion_counts,
                case_count=len(cases),
            ),
        }
    return result


def main() -> None:
    _wait_for_uq_outputs()
    spec = get_wbbs_model_spec("nnunet_multihead")
    summaries = [_evaluate_split(spec, split) for split in ("val", "test")]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for summary in summaries:
        (OUTPUT_ROOT / f"{summary['split']}.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
    report = [
        "# A2 Dual-Head Full Validation and Test Metrics",
        "",
        "Lesion overall is the independent `any` mask; sensitivity and specificity are also for that mask. "
        "Benign/malignant lesion-wise metrics use the two class masks and the canonical class-matched one-to-one rule. "
        "Bone output is unchanged by lesion UQ filtering, so bone columns repeat across methods.",
        "",
        *[item for summary in summaries for item in (_markdown_table(str(summary["split"]), summary), "")],
    ]
    (OUTPUT_ROOT / "summary.md").write_text("\n".join(report), encoding="utf-8")
    log.info(OUTPUT_ROOT / "summary.md")


if __name__ == "__main__":
    main()
