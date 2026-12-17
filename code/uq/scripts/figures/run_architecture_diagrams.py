"""Render architecture diagrams for all nine trained models with VisualTorch.

Runs on CPU by design, so it never competes with a sweep for the GPU. Tracing needs one forward
pass per model per style, at the real input shape so the printed dimension labels match what the
models actually consume:

- nnU-Net channel-stacks the paired views, so its input is (1, 2, 1024, 256).
- SegFormer concatenates the views along image width as 3-channel RGB, so its input is
  (1, 3, 1024, 512), which halves to the same 1024x256 per view.

Known limitation, from VisualTorch's own README and relevant to every multi-task model here:
tracing bases a node's drawn size on its *first* output tensor, so a head returning both lesion and
bone logits is sized by the lesion tensor alone. Downstream connections are still correct, and with
``show_dimension=True`` every output shape appears in the label. Treat the diagrams as structural,
not as a source of tensor sizes; the reference for those is
`context/general/controlled-experiment-protocol.md`.

Each render runs in its own subprocess. This is not defensive padding: the ``lenet`` style aborts
inside ``aggdraw`` at native level on these models, which a Python ``try/except`` cannot catch, and
that abort otherwise takes the whole batch down mid-run. Isolating each render means one bad
combination costs one combination.

``lenet`` is off by default for the same reason. Measured on nnU-Net + CBAM single-task, it lays out
a canvas 118,662 x 3,962 pixels at a reduced (1, 2, 256, 64) input and grows from there, so at the
real input it exceeds what aggdraw will draw. The style is built for shallow LeNet-like stacks, not
for encoder-decoder networks with this many layers. Pass ``--styles lenet`` to attempt it anyway.
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys

import torch


import visualtorch
from wbbs_lguq.paths import SEGFORMER_REPO, VISUALIZATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = VISUALIZATIONS / "architecture_diagrams"

# (backend, registry name, prose name for the filename and caption)
MODELS: tuple[tuple[str, str, str], ...] = (
    ("nnunet", "nnunet_single", "nnunet_single-task"),
    ("nnunet", "nnunetcbam_single", "nnunet-cbam_single-task"),
    ("nnunet", "nnunet_multihead", "nnunet_multi-task-head"),
    ("nnunet", "nnunetcbam_multihead", "nnunet-cbam_multi-task-head"),
    ("nnunet", "nnunet_multidecoder", "nnunet_multi-task-decoder"),
    ("nnunet", "a3_dual_decoder_cbam", "nnunet-cbam_multi-task-decoder"),
    ("segformer", "segformer_single", "segformer_single-task"),
    ("segformer", "segformer_multihead", "segformer_multi-task-head"),
    ("segformer", "segformer_multidecoder", "segformer_multi-task-decoder"),
)

INPUT_SHAPES = {
    "nnunet": (1, 2, 1024, 256),
    "segformer": (1, 3, 1024, 512),
}
STYLES = ("flow", "graph", "lenet")
DEFAULT_STYLES = ("flow", "graph")
RENDER_TIMEOUT_SECONDS = 900


def load_model(backend: str, model_name: str) -> torch.nn.Module:
    """Load on CPU without going through the adapter, since the diagram is of the whole model."""
    if backend == "nnunet":
        from wbbs_lguq.integrations.nnunet_wbbs import get_wbbs_model_spec, load_wbbs_nnunet_model

        model = load_wbbs_nnunet_model(get_wbbs_model_spec(model_name), device="cpu")
    elif backend == "segformer":
        from wbbs_lguq.integrations.segformer_wbbs import (
            get_segformer_model_spec,
            load_wbbs_segformer_model,
        )

        repository_root = SEGFORMER_REPO
        if str(repository_root) not in sys.path:
            sys.path.insert(0, str(repository_root))
        model = load_wbbs_segformer_model(
            get_segformer_model_spec(model_name), repository_root=repository_root, device="cpu"
        )
    else:
        raise ValueError(f"Unknown backend {backend!r}.")
    model.eval()
    return model


def _render_worker(backend: str, model_name: str, input_shape: tuple[int, ...], style: str,
                   destination: str) -> None:
    """Run one render. Executed in its own process so a native abort cannot kill the batch."""
    import visualtorch as worker_visualtorch

    model = load_model(backend, model_name)
    with torch.no_grad():
        image = worker_visualtorch.render(
            model, input_shape=input_shape, style=style, to_file=destination, show_dimension=True,
        )
    log.info(f"    canvas {getattr(image, 'size', None)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=None, choices=("nnunet", "segformer"),
                        help="Restrict to one backend; the two need different virtual environments.")
    parser.add_argument("--styles", default=",".join(DEFAULT_STYLES),
                        help=f"Comma-separated subset of: {','.join(STYLES)}. "
                             "lenet is excluded by default, see the module docstring.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    unknown = [s for s in styles if s not in STYLES]
    if unknown:
        raise SystemExit(f"Unknown style(s) {unknown}. Available: {list(STYLES)}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODELS if args.backend is None or m[0] == args.backend]
    failures: list[str] = []
    written: list[tuple[str, str]] = []

    for backend, model_name, label in models:
        input_shape = INPUT_SHAPES[backend]
        log.info(f"=== {label} ({backend}/{model_name}) input={input_shape} ===")

        for style in styles:
            destination = OUTPUT_ROOT / f"{label}__{style}.png"
            if destination.exists():
                destination.unlink()
            process = multiprocessing.Process(
                target=_render_worker,
                args=(backend, model_name, input_shape, style, str(destination)),
            )
            process.start()
            process.join(timeout=RENDER_TIMEOUT_SECONDS)

            if process.is_alive():
                process.terminate()
                process.join()
                message = f"{label}/{style}: timed out after {RENDER_TIMEOUT_SECONDS}s"
            elif process.exitcode != 0:
                # Includes native aborts inside aggdraw, which raise no Python exception.
                message = f"{label}/{style}: worker exited with code {process.exitcode}"
            elif not destination.exists():
                message = f"{label}/{style}: worker succeeded but wrote no file"
            else:
                size_mb = destination.stat().st_size / 1e6
                log.info(f"  {style}: {destination.name} ({size_mb:.1f} MB)")
                written.append((label, style))
                continue

            log.info(f"  FAILED {message}")
            failures.append(message)

    log.info(f"\nWrote {len(written)} diagram(s) to {OUTPUT_ROOT}")
    if failures:
        log.info(f"{len(failures)} failure(s):")
        for message in failures:
            log.info(f"  - {message}")


if __name__ == "__main__":
    main()
