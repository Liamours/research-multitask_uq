"""Parameter count and FLOPs per SegFormer model. Companion to
`run_parameter_counts_nnunet.py`; see that file's docstring for why. Run in the SegFormer venv
(repositories/segformer_multitask/.venv), since no single venv loads both backends' models.
"""
from __future__ import annotations

import json

import torch
from torch.utils.flop_counter import FlopCounterMode

from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.integrations.segformer_wbbs import default_segformer_model_specs
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW

OUTPUT_ROOT = EVALUATIONS / "architecture_significance"
CASE_ID = "bs80k_0001"
DATASET = "Dataset260_BS80KLesionBoneMT"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anterior = NNUNET_RAW / DATASET / "imagesTr" / f"{CASE_ID}_0000.png"
    posterior = NNUNET_RAW / DATASET / "imagesTr" / f"{CASE_ID}_0001.png"

    results = {}
    for spec in default_segformer_model_specs():
        resolved = resolve_lesion_model("segformer", spec.name, view="anterior", lesion_target="malignant", device=device)
        image = resolved.prepare(anterior, posterior)
        total_params = sum(p.numel() for p in resolved.model.parameters())
        trainable_params = sum(p.numel() for p in resolved.model.parameters() if p.requires_grad)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            resolved.model(image)
        flops = counter.get_total_flops()
        results[spec.name] = {
            "backend": "segformer",
            "model": spec.name,
            "task_mode": spec.task_mode,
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
    out_path = OUTPUT_ROOT / "parameter_counts_segformer.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
