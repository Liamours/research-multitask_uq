"""Parameter count and FLOPs per nnU-Net model, at the actual input shape the live inference path
uses (from `resolve_lesion_model`'s own `prepare()` closure, not an assumed shape).

Requested to address a capacity/parameter-count confound both Stanford paperreview.ai reviews
flagged: nnU-Net + multi-task-decoder has two decoders, so part of its gain over single-task could
be parameter count rather than the auxiliary bone supervision itself. Architecture-level facts only
(params, FLOPs), independent of which checkpoint's weights are loaded, so this uses the six
canonical registered names, not the retrained checkpoint.

Run in the nnU-Net venv (repositories/nnunetv2_multitask/.venv). Writes a JSON side file the SegFormer-venv
companion script and the final table-builder both read from, since no single venv loads both
backends' models.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.integrations.nnunet_wbbs import default_wbbs_model_specs
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW

OUTPUT_ROOT = EVALUATIONS / "architecture_significance"
CASE_ID = "bs80k_0001"
DATASET = "Dataset260_BS80KLesionBoneMT"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anterior = NNUNET_RAW / DATASET / "imagesTr" / f"{CASE_ID}_0000.png"
    posterior = NNUNET_RAW / DATASET / "imagesTr" / f"{CASE_ID}_0001.png"

    results = {}
    for spec in default_wbbs_model_specs():
        resolved = resolve_lesion_model("nnunet", spec.name, view="anterior", lesion_target="malignant", device=device)
        image = resolved.prepare(anterior, posterior)
        total_params = sum(p.numel() for p in resolved.model.parameters())
        trainable_params = sum(p.numel() for p in resolved.model.parameters() if p.requires_grad)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            resolved.model(image)
        flops = counter.get_total_flops()
        results[spec.name] = {
            "backend": "nnunet",
            "model": spec.name,
            "topology": spec.topology,
            "uses_cbam": spec.uses_cbam,
            "input_shape": list(image.shape),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "flops_forward_pass": flops,
        }
        print(f"{spec.name}: input={list(image.shape)} params={total_params:,} flops={flops:,}")
        del resolved
        if device.type == "cuda":
            torch.cuda.empty_cache()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_ROOT / "parameter_counts_nnunet.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
