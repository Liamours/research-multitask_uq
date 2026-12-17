"""Single-pass softmax region baselines for the retrained `a3_dual_decoder_cbam` checkpoint.

Companion to `run_softmax_region_baselines.py`, not an edit to it. That script's `--models` flag is
constrained by `argparse choices` to the six registered names, so it cannot accept an unregistered
model name without editing the file. Its output is already per-model
(`FILTERING_ROOT/<model_name>/baselines/...`) with no shared file at the `WBBS_FILTERING` root, so
once the model loop can run for one new name at all, there is nothing else to isolate. The per-case
loop body is duplicated here from the original's `main()`, since it was not factored into an
importable function; every helper it calls (`_view_probabilities`, `_positive_mask`,
`_region_records`, `verify_labeller_matches_package`, `_stored_areas`) is imported unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Import order matters: see run_full_lguq_matrix_nnunetcbam_multidecoder_retrain.py's comment.
_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_softmax_region_baselines import (  # noqa: E402
    TARGETS, VIEWS, _positive_mask, _region_records, _stored_areas, _view_probabilities,
    verify_labeller_matches_package,
)

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import _read_selected_ground_truth, load_wbbs_split_cases  # noqa: E402
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.integrations.nnunet_wbbs import (  # noqa: E402
    load_wbbs_nnunet_model, prepare_wbbs_png_pair, stride_multiple_from_plans,
)
from wbbs_lguq.paths import NNUNET_RAW, WBBS_FILTERING  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VERIFY_CASES = 3


def main() -> None:
    spec = get_wbbs_model_spec(MODEL_NAME)
    raw_dataset = NNUNET_RAW / spec.dataset_name
    model = load_wbbs_nnunet_model(spec, device=DEVICE)
    stride = stride_multiple_from_plans(spec.plans_path)

    for split in ("val", "test"):
        cases = load_wbbs_split_cases(raw_dataset, split)
        written: dict[tuple[str, str], list[str]] = {
            (view, target): [] for view in VIEWS for target in TARGETS
        }
        checked = 0
        for case in tqdm(cases, desc=f"{MODEL_NAME}:{split}", unit="case"):
            prepared = prepare_wbbs_png_pair(
                case.anterior_image, case.posterior_image, stride_multiple=stride
            ).to(DEVICE)
            with torch.no_grad():
                output = model(prepared.image)
            logits = output["lesion"] if isinstance(output, dict) else output
            height, width = prepared.original_hw
            logits = logits[..., :height, :width]

            for view in VIEWS:
                label_path = case.anterior_label if view == "anterior" else case.posterior_label
                for target in TARGETS:
                    probabilities = _view_probabilities(logits, view, target)
                    prediction = _positive_mask(probabilities, target)
                    ground_truth = _read_selected_ground_truth(label_path, target).to(prediction.device)
                    if checked < VERIFY_CASES:
                        verify_labeller_matches_package(prediction)
                    regions, ground_truth_regions, overlaps = _region_records(
                        probabilities, prediction, ground_truth
                    )
                    written[(view, target)].append(
                        json.dumps(
                            {
                                "case_id": case.case_id, "height": int(height), "width": int(width),
                                "ground_truth_pixels": int(ground_truth.sum().item()),
                                "regions": regions, "ground_truth_regions": ground_truth_regions,
                                "overlaps": overlaps,
                            },
                            sort_keys=True,
                        )
                    )
            checked += 1

        for (view, target), lines in written.items():
            directory = WBBS_FILTERING / MODEL_NAME / "baselines" / split / view / target
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (directory / "metadata.json").write_text(
                json.dumps({
                    "method": "softmax_region_baselines",
                    "scores": ["one_minus_mean_max_softmax", "mean_normalized_entropy", "inverse_area"],
                    "model_name": MODEL_NAME, "checkpoint_path": str(spec.checkpoint_path),
                    "plans_path": str(spec.plans_path), "raw_dataset": str(raw_dataset),
                    "split": split, "view": view, "lesion_target": target, "connectivity": 8,
                    "preprocessing_policy": "native_size_direct_forward",
                }, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            stored = _stored_areas(MODEL_NAME, split, view, target)
            if stored is not None:
                produced = [int(r["area"]) for line in lines for r in json.loads(line)["regions"]]
                status = "MATCH" if produced == stored else "MISMATCH"
                log.info(f"{status} {MODEL_NAME}:{split}:{view}:{target} "
                        f"regions={len(produced)} stored={len(stored)}")

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    log.info(f"\nDone. Output under {WBBS_FILTERING / MODEL_NAME / 'baselines'}")


if __name__ == "__main__":
    main()
