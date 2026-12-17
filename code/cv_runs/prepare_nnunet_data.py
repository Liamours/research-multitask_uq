"""Build the nnU-Net raw datasets, the preprocessed data and the five-fold split files of the camera-ready runs.

    uv run --project repositories/experiments python repositories/experiments/code/cv_runs/prepare_nnunet_data.py [--steps convert plans splits preprocess] [--processes 4]

convert     Dataset260 (lesion and skeleton) and Dataset261 (lesion only) from the BS-80K sources, with the converters of the fork
plans       copies the plans, dataset.json and fingerprint of the earlier runs (results/weights/nnunet) next to the preprocessed data,
            so every plan the camera-ready models use is the one of the paper
splits      writes splits_final.json (five {train, val} entries, the test part and the hold-out are in no entry) from the fold table
preprocess  nnU-Net preprocessing of every distinct data identifier the three models use
Each step skips work that already exists. Settings: repositories/experiments/configs/camera_ready.json.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_common import ROOT, load_spec, nnunet_environment, path_of, trainer_dir_name, use_fork_on_path, validate_folds  # noqa: E402


def check_source(spec: dict) -> None:
    """Missing labels would otherwise be interpreted as background by the converters."""
    source = path_of(spec, "source_root") / "bs80k"
    expected = ["data/whole_body-raster-raw", "labels/bone_region-segmentation/pseudo_label-2607",
                "labels/whole_body-lesion-segmentation/otsu_morphology-guarded_smooth"]
    missing = [name for name in expected if not (source / name).is_dir()]
    invalid = source / "data/archive/bs80k-invalid_list.xlsx"
    if not invalid.is_file() and not invalid.with_suffix(".xlsx.bz2").is_file():
        missing.append(str(invalid.relative_to(source)))
    if missing:
        raise SystemExit(f"Restore these inputs under {source}: {', '.join(missing)}")


def convert(spec: dict) -> None:
    os.environ.update(nnunet_environment(spec, spec["seeds"][0]))
    use_fork_on_path(spec)
    from nnunetv2.dataset_conversion.Dataset260_BS80KLesionBoneMT import convert_bs80k_to_nnunet_raw
    from nnunetv2.dataset_conversion.Dataset261_BS80KLesionOnly import convert_bs80k_lesion_only_to_nnunet_raw

    source, raw = path_of(spec, "source_root"), path_of(spec, "nnunet_raw")
    patient_folds = path_of(spec, "patient_folds")
    for name, function, kwargs in (("Dataset260_BS80KLesionBoneMT", convert_bs80k_to_nnunet_raw, {"patient_folds": patient_folds}),
                                   ("Dataset261_BS80KLesionOnly", convert_bs80k_lesion_only_to_nnunet_raw, {})):
        if (raw / name / "dataset.json").is_file():
            print(f"{name}: raw dataset exists, skipped")
            continue
        function(source, raw, name, False, **kwargs)
        print(f"{name}: converted")


def sanitize_plan_for_cv(plan_data: dict, config_name: str) -> dict:
    """Verify strictly per-image normalization and clear dataset-wide intensity statistics."""
    cfg = plan_data["configurations"][config_name]
    schemes = cfg["normalization_schemes"]
    use_mask = cfg["use_mask_for_norm"]
    if any(s != "ZScoreNormalization" for s in schemes) or any(use_mask):
        raise ValueError(f"Expected per-image ZScoreNormalization without mask, got {schemes}, {use_mask}")
    cleaned = dict(plan_data)
    cleaned["foreground_intensity_properties_per_channel"] = {str(i): {} for i in range(len(schemes))}
    return cleaned


def ensure_bone_ignore_in_dataset_json(dataset_data: dict, ignore_label: int) -> dict:
    tasks = dataset_data.get("multitask", {}).get("tasks", {})
    if "bone" in tasks:
        tasks["bone"]["labels"]["ignore"] = int(ignore_label)
    return dataset_data


def plans(spec: dict) -> None:
    reference, preprocessed = path_of(spec, "reference_weights"), path_of(spec, "nnunet_preprocessed")
    config_name = spec["data"]["nnunet_configuration"]
    bone_ignore = spec["data"]["bone_ignore_label"]
    for name in spec["queue"]["model_order"]:
        model = spec["models"][name]
        folder = reference / model["dataset_name"] / trainer_dir_name(spec, model)
        target = preprocessed / model["dataset_name"]
        target.mkdir(parents=True, exist_ok=True)
        plan_dst = target / f"{model['plans']}.json"
        if not plan_dst.is_file():
            plan_data = json.loads((folder / "plans.json").read_text(encoding="utf-8"))
            plan_dst.write_text(json.dumps(sanitize_plan_for_cv(plan_data, config_name), indent=4), encoding="utf-8")
        dataset_dst = target / "dataset.json"
        if not dataset_dst.is_file():
            dataset_data = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
            dataset_dst.write_text(json.dumps(ensure_bone_ignore_in_dataset_json(dataset_data, bone_ignore), indent=4), encoding="utf-8")
        print(f"{model['dataset_name']}: plans {model['plans']} in place")


def split_entries(table: dict) -> list[dict]:
    return [{"train": f["train"], "val": f["val"]} for f in table["folds"]]


def splits(spec: dict) -> None:
    entries = split_entries(validate_folds(spec))
    for dataset_name in sorted({m["dataset_name"] for m in spec["models"].values()}):
        target = path_of(spec, "nnunet_preprocessed") / dataset_name / "splits_final.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        print(f"{dataset_name}: splits_final.json with {len(entries)} folds")


def preprocess(spec: dict, processes: int) -> None:
    preprocessed = path_of(spec, "nnunet_preprocessed")
    done = set()
    for model in spec["models"].values():
        plan_file = preprocessed / model["dataset_name"] / f"{model['plans']}.json"
        identifier = json.loads(plan_file.read_text(encoding="utf-8"))["configurations"][spec["data"]["nnunet_configuration"]]["data_identifier"]
        if (model["dataset"], identifier) in done:
            continue
        done.add((model["dataset"], identifier))
        data_folder = preprocessed / model["dataset_name"] / identifier
        expected = spec["data"]["cases"] * spec["data"]["files_per_preprocessed_case"]
        if data_folder.is_dir() and sum(1 for f in data_folder.iterdir() if f.is_file()) == expected:
            print(f"{identifier}: preprocessed data complete ({expected} files), skipped")
            continue
        # A crashed worker (seen once, memory pressure while another job ran) leaves a partial folder: start from an empty one,
        # and retry once with half the processes before giving up.
        for attempt, workers in enumerate((processes, max(1, processes // 2)), 1):
            if data_folder.is_dir():
                shutil.rmtree(data_folder)
            command = [sys.executable, "-c", "from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import preprocess_entry; preprocess_entry()",
                       "-d", str(model["dataset"]), "-plans_name", model["plans"], "-c", spec["data"]["nnunet_configuration"], "-np", str(workers)]
            print(f"$ attempt {attempt}:", " ".join(command[3:]), flush=True)
            if subprocess.run(command, env=nnunet_environment(spec, spec["seeds"][0])).returncode == 0:
                break
        else:
            raise SystemExit(f"{identifier}: preprocessing failed twice; close other jobs and rerun")
        found = sum(1 for f in data_folder.iterdir() if f.is_file())
        if found != expected:
            raise SystemExit(f"{identifier}: {found} files after preprocessing, expected {expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", nargs="+", default=["convert", "plans", "splits", "preprocess"],
                        choices=["convert", "plans", "splits", "preprocess"])
    parser.add_argument("--processes", type=int, help="override spec data.preprocess_processes")
    args = parser.parse_args()
    spec = load_spec()
    args.processes = args.processes or spec["data"]["preprocess_processes"]
    validate_folds(spec)
    if "convert" in args.steps:
        check_source(spec)
        convert(spec)
    if "plans" in args.steps:
        plans(spec)
    if "splits" in args.steps:
        splits(spec)
    if "preprocess" in args.steps:
        preprocess(spec, args.processes)
    print("done:", ROOT)


if __name__ == "__main__":
    main()
