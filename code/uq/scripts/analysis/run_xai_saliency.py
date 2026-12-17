"""Qualitative XAI saliency overlays: {input path(s)} -> {gradient-based saliency, per case/method} ->
{output path(s)}.

dataset/nnunet/nnUNet_raw/Dataset260_BS80KLesionBoneMT (imagesTr, split_seed42.csv)
    -> for each case: resolve_lesion_model, run one XAI method, overlay via viz.overlays.overlay_heatmap
    -> analyses/visualizations/xai/<backend>_<model>/<view>_<lesion_target>/<method>/<case_id>.png
       analyses/evaluations/xai/<backend>_<model>_<view>_<lesion_target>_manifest.md

Deliberately not a metric table: this is qualitative visualization, not scored against ground truth,
and not part of the UQ method comparison (nine_model_comparison.py / fission_point_comparison.py).
Do not add ground-truth-scored columns to the manifest below.

Implements the gradient family (vanilla_gradient, smoothgrad, integrated_gradients, grad_cam,
grad_cam_plusplus) plus occlusion (opt-in, not in the default --method set - cost scales with tile
count). ``--method`` is a repeatable flag so later methods (attention_entropy, ...) slot in without
restructuring the CLI.
"""
from __future__ import annotations

import argparse
import functools

import torch
from PIL import Image

from wbbs_lguq import runlog
from wbbs_lguq.evaluation.scoring_run import gradient_target, load_split_cases
from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.paths import EVALUATIONS, VISUALIZATIONS
from wbbs_lguq.viz.overlays import overlay_heatmap, to_numpy_image, to_rgb
from wbbs_lguq.xai import (
    grad_cam,
    grad_cam_plusplus,
    input_gradient,
    integrated_gradients,
    occlusion_sensitivity,
    smoothgrad,
)

log = runlog.configure(__file__)

INPUT_GRADIENT_METHODS = {
    "vanilla_gradient": input_gradient,
    "smoothgrad": smoothgrad,
    "integrated_gradients": integrated_gradients,
}
GRADCAM_METHODS = {
    "grad_cam": grad_cam,
    "grad_cam_plusplus": grad_cam_plusplus,
}
# Not in DEFAULT_METHODS: cost is O((H/stride)*(W/stride)) forward passes, opt-in via --method only.
OTHER_METHODS = {
    "occlusion": occlusion_sensitivity,
}
DEFAULT_METHODS = list(INPUT_GRADIENT_METHODS) + list(GRADCAM_METHODS)
METHOD_NAMES = DEFAULT_METHODS + list(OTHER_METHODS)
LESION_CLASS_INDEX = {"any": 1, "benign": 1, "malignant": 2}
OUTPUT_ROOT = VISUALIZATIONS / "xai"
MANIFEST_ROOT = EVALUATIONS / "xai"


def _canvas_for_heatmap(canvas, heatmap_shape: tuple[int, int], adapter):
    """Match the rendered canvas to one heatmap's shape.

    The gradient-family methods (xai.gradients) return a map shaped like the raw model input; the
    Grad-CAM family returns one shaped like the adapter's own output (`probabilities.shape[-2:]`).
    Those coincide for nnU-Net (views stacked as channels) but not for SegFormer (views concatenated
    along width, so the adapter's per-view output is half the raw input's width) - crop rather than
    resize, so the overlay pixels line up exactly with the heatmap instead of being interpolated.
    """
    if tuple(canvas.shape[:2]) == heatmap_shape:
        return canvas
    height, width = heatmap_shape
    if canvas.shape[0] == height and canvas.shape[1] == 2 * width:
        view = getattr(adapter, "view", None)
        if view not in ("anterior", "posterior"):
            raise AttributeError("Canvas is double-width but adapter has no resolvable `.view`.")
        return canvas[:, :width] if view == "anterior" else canvas[:, width:]
    raise ValueError(f"Cannot align canvas {tuple(canvas.shape[:2])} with heatmap shape {heatmap_shape}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("nnunet", "segformer"))
    parser.add_argument("--model", required=True, help="Registry name, e.g. nnunet_late.")
    parser.add_argument("--view", required=True, choices=("anterior", "posterior"))
    parser.add_argument("--lesion-target", default="malignant", choices=("any", "benign", "malignant"))
    parser.add_argument("--method", nargs="+", default=DEFAULT_METHODS, choices=METHOD_NAMES)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--case-ids", nargs="+", default=None)
    parser.add_argument("--target-name", default=None,
                        help="Grad-CAM hook target. Default: evaluation.scoring_run.gradient_target().")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device={device}")

    cases = load_split_cases(args.split)
    if args.case_ids:
        wanted = set(args.case_ids)
        cases = [case for case in cases if case[0] in wanted]
    elif args.max_cases is not None:
        cases = cases[: args.max_cases]
    if not cases:
        raise SystemExit("No cases selected.")

    resolved = resolve_lesion_model(
        args.backend, args.model, view=args.view, lesion_target=args.lesion_target, device=device
    )
    class_index = LESION_CLASS_INDEX[args.lesion_target]

    methods = dict(INPUT_GRADIENT_METHODS)
    methods.update(OTHER_METHODS)
    if any(name in GRADCAM_METHODS for name in args.method):
        target_name = args.target_name or gradient_target(args.backend, args.model)
        log.info(f"grad-cam target: {target_name}")
        for name, function in GRADCAM_METHODS.items():
            methods[name] = functools.partial(function, target_name=target_name)

    destination_root = OUTPUT_ROOT / f"{args.backend}_{args.model}" / f"{args.view}_{args.lesion_target}"
    attempted: list[str] = []
    skipped: list[tuple[str, str]] = []

    for case_id, anterior_path, posterior_path, *_ in cases:
        log.info(f"{case_id}")
        try:
            image = resolved.prepare(anterior_path, posterior_path)
        except Exception as error:  # noqa: BLE001 - report and continue, one bad case shouldn't abort the run
            skipped.append((case_id, f"prepare failed: {error}"))
            continue
        full_canvas = to_rgb(to_numpy_image(image, image_channel=0))
        for method_name in args.method:
            method = methods[method_name]
            heatmap = method(resolved.adapter, image, class_index)
            canvas = _canvas_for_heatmap(full_canvas, tuple(heatmap.shape), resolved.adapter)
            overlay = overlay_heatmap(canvas, heatmap)
            method_root = destination_root / method_name
            method_root.mkdir(parents=True, exist_ok=True)
            Image.fromarray(overlay).save(method_root / f"{case_id}.png")
        attempted.append(case_id)

    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_ROOT / f"{args.backend}_{args.model}_{args.view}_{args.lesion_target}_manifest.md"
    lines = [
        f"# XAI saliency run: {args.backend}/{args.model}, {args.view}/{args.lesion_target}",
        "",
        "Provenance only - not scored against ground truth, not a metric table.",
        "",
        f"Split: {args.split}. Methods: {', '.join(args.method)}.",
        f"Attempted: {len(attempted)}. Skipped: {len(skipped)}.",
    ]
    if skipped:
        lines.append("")
        lines.append("Skipped cases:")
        lines.extend(f"- {case_id}: {reason}" for case_id, reason in skipped)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"wrote {manifest_path}")
    log.info(f"attempted={len(attempted)} skipped={len(skipped)}")


if __name__ == "__main__":
    main()
