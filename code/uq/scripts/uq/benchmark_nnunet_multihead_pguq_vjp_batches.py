"""Benchmark exact PGUQ VJP batch sizes on representative saved validation maps."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import torch


from wbbs_lguq.evaluation.progress import CaseProgressReporter  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.integrations.nnunet_wbbs import (  # noqa: E402
    WBBSLesionAdapter,
    load_wbbs_nnunet_model,
    prepare_wbbs_png_pair,
    stride_multiple_from_plans,
)
from wbbs_lguq.pguq import PixelGradientsUQ  # noqa: E402
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING, WORKSPACE
from wbbs_lguq import runlog

log = runlog.configure(__file__)


RAW_DATASET = NNUNET_LESION_BONE_DATASET
MAP_DIRECTORY = (
    WORKSPACE
    / "output"
    / "wbbs_filtering"
    / "nnunet_multihead"
    / "pguq"
    / "val"
    / "anterior"
    / "any"
    / "cases"
)
OUTPUT_DIRECTORY = WBBS_FILTERING / "nnunet_multihead" / "pguq_worker"


@dataclass(frozen=True)
class TrialResult:
    case_id: str
    selected_pixels: int
    vjp_batch_size: int
    seconds: float | None
    peak_gpu_mib: float | None
    exact: bool
    max_abs_error: float | None
    outcome: str


def _load_payload(path: Path) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid map payload: {path}")
    required = {"case_id", "baseline_prediction_mask", "scores", "selected_pixel_count", "is_complete"}
    if not required.issubset(payload):
        raise ValueError(f"Incomplete map payload: {path}")
    if not bool(payload["is_complete"]):
        raise ValueError(f"Refusing incomplete PGUQ map: {path}")
    return payload


def _representative_paths(sample_count: int) -> list[Path]:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    scored = sorted(
        (
            (selected_pixels, path)
            for path in MAP_DIRECTORY.glob("*.pt")
            for selected_pixels in (int(_load_payload(path)["selected_pixel_count"]),)
            if selected_pixels > 0
        ),
        key=lambda item: (item[0], item[1].name),
    )
    if len(scored) < sample_count:
        raise ValueError(f"Need {sample_count} complete maps, found {len(scored)} in {MAP_DIRECTORY}.")
    if sample_count == 1:
        return [scored[len(scored) // 2][1]]
    # Use the interquartile range rather than the absolute maximum: a rare
    # thousand-pixel prediction is important for stress testing, but it would
    # dominate a representative throughput benchmark.
    indices = [
        round((0.25 + 0.50 * index / (sample_count - 1)) * (len(scored) - 1))
        for index in range(sample_count)
    ]
    return [scored[index][1] for index in indices]


def _write_report(results: list[TrialResult], batches: tuple[int, ...], sample_paths: list[Path]) -> Path:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    grouped: dict[int, list[TrialResult]] = {batch: [] for batch in batches}
    for result in results:
        grouped[result.vjp_batch_size].append(result)
    summary: dict[str, object] = {}
    for batch, rows in grouped.items():
        completed = [row for row in rows if row.outcome == "ok"]
        summary[str(batch)] = {
            "trial_count": len(rows),
            "all_exact": len(completed) == len(rows) and all(row.exact for row in completed),
            "mean_seconds": None if not completed else sum(row.seconds for row in completed if row.seconds is not None) / len(completed),
            "mean_peak_gpu_mib": None if not completed else sum(row.peak_gpu_mib for row in completed if row.peak_gpu_mib is not None) / len(completed),
        }
    viable = [
        (int(batch), values["mean_seconds"])
        for batch, values in summary.items()
        if values["all_exact"] and values["mean_seconds"] is not None
    ]
    fastest = min(viable, key=lambda item: item[1])[0] if viable else None
    report = {
        "model": "nnunet_multihead",
        "split": "validation",
        "view": "anterior",
        "lesion_target": "any",
        "target_name": "decoder.block_6",
        "sample_map_paths": [str(path) for path in sample_paths],
        "batches": list(batches),
        "results": [asdict(result) for result in results],
        "summary_by_batch": summary,
        "recommended_vjp_batch_size": fastest,
    }
    json_path = OUTPUT_DIRECTORY / "batch_benchmark_1_to_4.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Exact PGUQ Batch 1–4 Benchmark",
        "",
        "All trials must exactly match the preserved complete validation maps.",
        "",
        "| Batch | Exact | Mean seconds | Mean peak GPU MiB |",
        "| ---: | :---: | ---: | ---: |",
    ]
    for batch in batches:
        values = summary[str(batch)]
        seconds = values["mean_seconds"]
        memory = values["mean_peak_gpu_mib"]
        lines.append(
            f"| {batch} | {values['all_exact']} | "
            f"{'—' if seconds is None else f'{seconds:.3f}'} | "
            f"{'—' if memory is None else f'{memory:.1f}'} |"
        )
    lines.extend(("", f"Recommended exact batch size: `{fastest}`."))
    markdown_path = OUTPUT_DIRECTORY / "batch_benchmark_1_to_4.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return markdown_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4])
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)
    batches = tuple(args.batches)
    if not batches or any(batch <= 0 for batch in batches) or len(set(batches)) != len(batches):
        raise ValueError("batches must be unique positive integers.")
    sample_paths = _representative_paths(args.sample_count)
    payloads = [_load_payload(path) for path in sample_paths]
    spec = get_wbbs_model_spec("nnunet_multihead")
    model = load_wbbs_nnunet_model(spec, device="cuda")
    stride = stride_multiple_from_plans(spec.plans_path)
    progress = CaseProgressReporter(
        status_path=OUTPUT_DIRECTORY / "batch_benchmark_status.json",
        label="pguq-batch-benchmark",
        total_cases=len(payloads) * len(batches),
        completed_cases=0,
    )
    results: list[TrialResult] = []
    completed = 0
    try:
        # CUDA work is asynchronous. Warm each requested VJP shape once, then
        # synchronize so startup and queued work cannot contaminate a timed run.
        warmup_payload = payloads[0]
        warmup_mask = warmup_payload["baseline_prediction_mask"]
        if not isinstance(warmup_mask, torch.Tensor):
            raise ValueError("Invalid warm-up mask payload.")
        warmup_prepared = prepare_wbbs_png_pair(
            RAW_DATASET / "imagesTr" / f"{warmup_payload['case_id']}_0000.png",
            RAW_DATASET / "imagesTr" / f"{warmup_payload['case_id']}_0001.png",
            stride_multiple=stride,
        ).to("cuda")
        warmup_adapter = WBBSLesionAdapter(
            model, "anterior", "any", crop_hw=warmup_prepared.original_hw
        )
        warmup_scorer = PixelGradientsUQ(
            warmup_adapter, warmup_adapter.positive_class_index, auxiliary_target="predicted"
        )
        for batch in batches:
            torch.cuda.empty_cache()
            warmup_scorer.score_full_map(
                warmup_prepared.image,
                warmup_mask.to("cuda"),
                "decoder.block_6",
                vjp_batch_size=batch,
            )
            torch.cuda.synchronize()
        for payload_index, payload in enumerate(payloads):
            case_id = str(payload["case_id"])
            mask = payload["baseline_prediction_mask"]
            reference = payload["scores"]
            if not isinstance(mask, torch.Tensor) or not isinstance(reference, torch.Tensor):
                raise ValueError(f"Invalid tensor payload for {case_id}.")
            prepared = prepare_wbbs_png_pair(
                RAW_DATASET / "imagesTr" / f"{case_id}_0000.png",
                RAW_DATASET / "imagesTr" / f"{case_id}_0001.png",
                stride_multiple=stride,
            ).to("cuda")
            adapter = WBBSLesionAdapter(model, "anterior", "any", crop_hw=prepared.original_hw)
            scorer = PixelGradientsUQ(adapter, adapter.positive_class_index, auxiliary_target="predicted")
            # Rotate order across cases so a batch size does not always receive
            # the same warm/cold position.
            offset = payload_index % len(batches)
            ordered_batches = batches[offset:] + batches[:offset]
            for batch in ordered_batches:
                trial_name = f"{case_id}:batch{batch}"
                progress.on_case_start(trial_name, completed, len(payloads) * len(batches))
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                try:
                    result = scorer.score_full_map(
                        prepared.image,
                        mask.to("cuda"),
                        "decoder.block_6",
                        vjp_batch_size=batch,
                    )
                    torch.cuda.synchronize()
                    seconds = perf_counter() - started
                    difference = (result.scores.cpu() - reference).abs()
                    max_abs_error = float(difference.max().item())
                    exact = bool(torch.allclose(result.scores.cpu(), reference, rtol=1e-5, atol=1e-5))
                    outcome = "ok" if exact else "mismatch"
                    peak_mib = torch.cuda.max_memory_allocated() / 1024 / 1024
                    results.append(
                        TrialResult(
                            case_id=case_id,
                            selected_pixels=int(payload["selected_pixel_count"]),
                            vjp_batch_size=batch,
                            seconds=seconds,
                            peak_gpu_mib=peak_mib,
                            exact=exact,
                            max_abs_error=max_abs_error,
                            outcome=outcome,
                        )
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    results.append(
                        TrialResult(
                            case_id=case_id,
                            selected_pixels=int(payload["selected_pixel_count"]),
                            vjp_batch_size=batch,
                            seconds=None,
                            peak_gpu_mib=None,
                            exact=False,
                            max_abs_error=None,
                            outcome="out_of_memory",
                        )
                    )
                completed += 1
                progress.on_case_complete(trial_name, completed, len(payloads) * len(batches))
        report = _write_report(results, batches, sample_paths)
        progress.close(successful=True)
    except BaseException:
        progress.close(successful=False)
        raise
    log.info(report)


if __name__ == "__main__":
    main()
