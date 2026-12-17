"""Measure parameter counts and real inference latency for all six WBBS nnU-Net models.

Distinct from `context/nnunetv2/model-efficiency-audit.md`, which only covers 3 of 6
models (no CBAM) and whose timing numbers are explicitly training-step benchmarks, not
inference. This script measures actual forward-pass wall-clock time via
`load_wbbs_nnunet_model`, the same loader used for LGUQ/PGUQ, at each model's real
padded input shape, batch size 1, GPU, CUDA-synchronized timing with warm-up discarded.
"""

from __future__ import annotations

import json
import time

import torch


from wbbs_lguq.integrations.nnunet_wbbs import (  # noqa: E402
    default_wbbs_model_specs,
    load_wbbs_nnunet_model,
)
from wbbs_lguq.paths import EVALUATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)


OUTPUT_ROOT = EVALUATIONS / "computational_efficiency"
INPUT_SHAPE = (1, 2, 1024, 256)  # matches prepare_wbbs_pair's padded output for a 1024x256 view pair
WARMUP_RUNS = 10
TIMED_RUNS = 50


def _count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _benchmark_inference(model: torch.nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    example = torch.randn(*INPUT_SHAPE, device=device)
    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            model(example)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings_ms = []
        for _ in range(TIMED_RUNS):
            start = time.perf_counter()
            model(example)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings_ms.append((time.perf_counter() - start) * 1000.0)
    timings = torch.tensor(timings_ms)
    return {
        "mean_ms": float(timings.mean()),
        "std_ms": float(timings.std()),
        "min_ms": float(timings.min()),
        "max_ms": float(timings.max()),
        "median_ms": float(timings.median()),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in default_wbbs_model_specs():
        log.info(f"{spec.name}: loading...")
        model = load_wbbs_nnunet_model(spec, device=device)
        parameter_count = _count_parameters(model)
        timing = _benchmark_inference(model, device)
        rows.append(
            {
                "name": spec.name,
                "topology": spec.topology,
                "uses_cbam": spec.uses_cbam,
                "parameter_count": parameter_count,
                "input_shape": list(INPUT_SHAPE),
                "device": str(device),
                "warmup_runs": WARMUP_RUNS,
                "timed_runs": TIMED_RUNS,
                **{f"inference_{key}": value for key, value in timing.items()},
            }
        )
        log.info(f"{spec.name}: {parameter_count:,} params, {timing['mean_ms']:.2f} +/- {timing['std_ms']:.2f} ms/inference")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (OUTPUT_ROOT / "computational_efficiency.json").write_text(
        json.dumps({"device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "rows": rows}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Computational efficiency: parameter count and inference latency",
        "",
        f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}. "
        f"Batch size 1, input shape {list(INPUT_SHAPE)}, {WARMUP_RUNS} warm-up + {TIMED_RUNS} timed runs per model.",
        "",
        "| Model | Params | Inference mean (ms) | Std (ms) | Median (ms) | Min (ms) | Max (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['parameter_count']:,} | {row['inference_mean_ms']:.2f} | "
            f"{row['inference_std_ms']:.2f} | {row['inference_median_ms']:.2f} | "
            f"{row['inference_min_ms']:.2f} | {row['inference_max_ms']:.2f} |"
        )
    (OUTPUT_ROOT / "computational_efficiency.md").write_text("\n".join(lines), encoding="utf-8")
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
