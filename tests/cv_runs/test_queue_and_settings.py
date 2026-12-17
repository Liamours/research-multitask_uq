"""Queue order, the environment of a nnU-Net job, and the run settings of the fork. Run with the experiment environment:

    uv run --project repositories/experiments --with pytest pytest repositories/experiments/tests/cv_runs/test_queue_and_settings.py
"""
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "code" / "cv_runs"
sys.path.insert(0, str(SCRIPTS))
import cv_common  # noqa: E402
import run_queue  # noqa: E402


def test_source_precedes_each_dependent_model():
    spec = cv_common.load_spec()
    jobs = run_queue.job_order(spec, spec["queue"]["model_order"], [0, 1], [42])
    for index, (model, fold, seed) in enumerate(jobs):
        if model == "mauf_net":
            assert jobs.index(("cbam_single", fold, seed)) < index  # the warm-start source comes first


def test_job_order_matches_seven_setting_split_plan():
    spec = cv_common.load_spec()
    all_models = list(spec["models"]) + spec["sota"]["models"]
    jobs = run_queue.job_order(spec, all_models, list(range(5)), spec["seeds"])
    pairs = {(fold, seed) for _, fold, seed in jobs}
    assert pairs == {(0, 42), (1, 42), (2, 42), (3, 42), (4, 42), (0, 43), (0, 44)}
    # 7 settings x 3 E2 models (21) + 1 cbam_continue + 2 SOTA = 24 jobs
    assert len(jobs) == 24
    e2_and_control = run_queue.job_order(spec, spec["queue"]["model_order"] + spec["queue"]["control_models"],
                                         list(range(5)), spec["seeds"])
    assert len(e2_and_control) == 22


def test_smoke_tag_moves_every_output_root():
    spec = cv_common.load_spec("smoke")
    assert spec["paths"]["results_root"].endswith("_smoke") and spec["paths"]["run_root"].endswith("_smoke")
    assert cv_common.load_spec()["paths"]["results_root"] == "results/weights/cv/seed_{seed}"


def test_environment_has_seed_and_separate_results_per_seed():
    spec = cv_common.load_spec()
    a, b = cv_common.nnunet_environment(spec, 42), cv_common.nnunet_environment(spec, 43)
    assert a["WBBS_SEED"] == "42" and b["WBBS_SEED"] == "43" and a["nnUNet_results"] != b["nnUNet_results"]
    assert "nnunetv2_multitask" in a["PYTHONPATH"]


def test_warm_start_path_comes_from_the_results_root_of_the_seed(monkeypatch, tmp_path):
    spec = cv_common.load_spec()
    monkeypatch.setenv("nnUNet_raw", str(tmp_path))
    monkeypatch.setenv("nnUNet_preprocessed", str(tmp_path))
    monkeypatch.setenv("nnUNet_results", str(tmp_path / "seed_43"))
    monkeypatch.syspath_prepend(str(cv_common.path_of(spec, "nnunet_repo")))
    from nnunetv2.training.nnUNetTrainer.cv_settings import env_int, single_task_checkpoint

    path = single_task_checkpoint(3)
    assert path == tmp_path / "seed_43" / "Dataset261_BS80KLesionOnly" / "nnUNetTrainerMultiTask_100epochs__nnUNetPlansA1ControlledBatch4CBAMPostNorm__2d" / "fold_3" / "checkpoint_final.pth"
    monkeypatch.setenv("WBBS_WARM_START_PATH", str(tmp_path / "x.pth"))
    assert single_task_checkpoint(3) == tmp_path / "x.pth"
    monkeypatch.setenv("WBBS_EPOCHS", "2")
    assert env_int("WBBS_EPOCHS") == 2 and env_int("WBBS_NOT_SET") is None


def test_folds_match_manifest_and_both_training_datasets(tmp_path):
    from prepare_nnunet_data import split_entries
    import csv
    import json

    spec = cv_common.load_spec()
    table = cv_common.validate_folds(spec)
    with cv_common.path_of(spec, "manifest").open() as handle:
        patients = {f"bs80k_{int(row['patient_id'].split('_')[1]):04d}": row["split"]
                    for row in csv.DictReader(handle) if row["mask_set"] == "skeleton_masks"}
    assert len(patients) == 3247
    patients = {case: split for case, split in patients.items() if split in ("train", "validation", "test")}
    assert len(patients) == 2925
    assert set(table["holdout"]) == {case for case, split in patients.items() if split == "test"}
    assert {case for fold in table["folds"] for case in fold["test"]} == (
        set(patients) - set(table["holdout"]) - {"bs80k_3216"})
    for model in spec["models"].values():
        dataset = cv_common.path_of(spec, "nnunet_preprocessed") / model["dataset_name"]
        assert (dataset / f"{model['plans']}.json").is_file()
        assert json.loads((dataset / "splits_final.json").read_text()) == split_entries(table)
    table["folds"][0]["train"][0] = table["holdout"][0]
    spec["paths"]["fold_table"] = str(tmp_path / "folds.json")
    cv_common.path_of(spec, "fold_table").write_text(json.dumps(table))
    with pytest.raises(ValueError, match="fold 0"):
        cv_common.validate_folds(spec)


def test_restart_after_failure_and_preserve_control_source(monkeypatch, tmp_path):
    spec = cv_common.load_spec("smoke")
    spec["paths"].update(run_root=str(tmp_path / "cv"), results_root=str(tmp_path / "seed_{seed}"),
                         baselines_root=str(tmp_path / "external"))
    spec["training"]["min_free_gb"] = 0
    jobs = run_queue.job_order(spec, list(spec["models"]) + spec["sota"]["models"], [0], [42])
    trained, evaluated = [], []

    def train(spec, model, fold, seed, env, tag):
        assert tag == "smoke" and env["WBBS_EPOCHS"] == "2" and env["nnUNet_compile"] == "false"
        assert "WBBS_WARM_START_PATH" not in env
        if model in ("mauf_net", "cbam_continue"):
            assert cv_common.final_checkpoint(spec, "cbam_single", fold, seed).exists()
        checkpoint = cv_common.final_checkpoint(spec, model, fold, seed)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        trained.append(model)
        return 0

    def evaluate(spec, model, fold, seed, tag, smoke):
        evaluated.append(model)
        if len(evaluated) == 2:
            return 1
        folder = tmp_path / "cv" / "runs" / cv_common.run_id(model, fold, seed)
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text("{}")
        return 0

    def external(spec, model, smoke):
        trained.append(model)
        folder = run_queue.output_dir(spec, model)
        folder.mkdir(parents=True)
        (folder / "holdout_summary.json").write_text("{}")
        return 0

    monkeypatch.setenv("WBBS_WARM_START_PATH", "wrong-seed.pth")
    monkeypatch.setattr(run_queue, "gpu_busy", lambda spec: False)
    monkeypatch.setattr(run_queue, "check_inputs", lambda *args: None)
    monkeypatch.setattr(run_queue, "train", train)
    monkeypatch.setattr(run_queue, "evaluate", evaluate)
    monkeypatch.setattr(run_queue, "run_sota", external)
    with pytest.raises(SystemExit, match="evaluation"):
        run_queue.execute(spec, jobs, True, False, clean=True)
    for _ in range(2):
        run_queue.execute(spec, jobs, True, False, clean=True)
    assert trained == [m for m, _, _ in jobs]
    assert evaluated == ["cbam_single", "mauf_net", "mauf_net", "baseline", "cbam_continue"]
    spec["training"]["epochs"] += 1
    with pytest.raises(SystemExit, match="settings changed"):
        run_queue.execute(spec, jobs, True, False)


def test_compare_table_reads_all_four_holdout_summaries_without_legacy_csvs(monkeypatch, tmp_path):
    import csv
    import json

    draft = Path(__file__).resolve().parents[3] / "draft_writing"
    monkeypatch.syspath_prepend(str(draft / "scripts"))
    import build_table_compare as compare

    config_path = draft / "configs/table_compare_cv.json"
    config = json.loads(config_path.read_text())
    monkeypatch.setattr(compare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_table_compare.py", "--config", str(config_path)])
    with pytest.raises(SystemExit, match="Missing hold-out"):
        compare.main()
    for row in config["baselines"] + config["proposed"]:
        suffix = row["setting"]
        summary = tmp_path / row["summary_json"]
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({"holdout": {
            f"dice_{suffix}": 0.45, f"fp_per_case_{suffix}": 0.9, f"lesion_sensitivity_{suffix}": 0.6,
            "region_auc_metaseg": 0.7, "sensitivity_at_0.5_fp_metaseg": 0.5}}))
    for row in config["external"]:
        path = tmp_path / row["metrics_json"]
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"malignant_dice": 0.35, "skeleton_dice": None, "fp_per_case": 1, "matched": 0.5}))
    compare.main()
    with (tmp_path / config["paths"]["output_csv"]).open() as handle:
        assert [row["model"] for row in csv.DictReader(handle)] == [
            "nnU-Net, single-task", "Bone-Segnet", "Joint U-Net", "MAUF-Net"]


def test_sota_resolves_local_environment_and_requires_pretraining(tmp_path):
    import json
    import os

    spec = cv_common.load_spec()
    spec["paths"]["baselines_repo"] = str(tmp_path)
    (tmp_path / "configs").mkdir()
    weights = tmp_path / "weights.pth"
    config = tmp_path / "configs/example.json"
    config.write_text(json.dumps({"model": {"pretrained": str(weights)}}))
    with pytest.raises(SystemExit, match="pretrained"):
        run_queue.sota_inputs(spec, "example")
    weights.touch()
    interpreter = tmp_path / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    assert run_queue.sota_inputs(spec, "example") == (interpreter, config)


def test_patient_folds_env_and_sanitized_plans():
    import json
    from prepare_nnunet_data import sanitize_plan_for_cv

    spec = cv_common.load_spec()
    env = cv_common.nnunet_environment(spec, 42)
    assert Path(env["WBBS_PATIENT_FOLDS"]) == cv_common.path_of(spec, "patient_folds")
    dataset_json = json.loads(
        (cv_common.path_of(spec, "nnunet_preprocessed") / "Dataset260_BS80KLesionBoneMT" / "dataset.json").read_text()
    )
    assert dataset_json["multitask"]["tasks"]["bone"]["labels"]["ignore"] == 13
    for model in spec["models"].values():
        plan_path = cv_common.path_of(spec, "nnunet_preprocessed") / model["dataset_name"] / f"{model['plans']}.json"
        plan = json.loads(plan_path.read_text())
        assert plan["foreground_intensity_properties_per_channel"] == {"0": {}, "1": {}}
        assert sanitize_plan_for_cv(plan, "2d")["foreground_intensity_properties_per_channel"] == {"0": {}, "1": {}}
    bad = {"configurations": {"2d": {"normalization_schemes": ["CTNormalization"], "use_mask_for_norm": [False]}}}
    with pytest.raises(ValueError, match="ZScoreNormalization"):
        sanitize_plan_for_cv(bad, "2d")


def test_bone_ignore_map_and_baseline_configs(monkeypatch):
    import json

    spec = cv_common.load_spec()
    monkeypatch.syspath_prepend(str(cv_common.path_of(spec, "nnunet_repo")))
    from nnunetv2.training.nnUNetTrainer.cv_settings import load_bone_ignore_map

    folds_csv = cv_common.path_of(spec, "patient_folds")
    ignore_map = load_bone_ignore_map(folds_csv)
    assert len(ignore_map) == 2925
    assert ignore_map["bs80k_0001"] == {"anterior": False, "posterior": True}
    assert ignore_map["bs80k_0003"] == {"anterior": True, "posterior": True}
    assert ignore_map["bs80k_3216"] == {"anterior": True, "posterior": True}
    manual_count = sum(not v for flags in ignore_map.values() for v in flags.values())
    assert manual_count == 3414  # 3,414 manual views across active cases (bs80k_3216 excluded)

    baselines_cfg = cv_common.path_of(spec, "baselines_configs")
    bone_cfg = json.loads((baselines_cfg / "bone_segnet.json").read_text(encoding="utf-8"))
    assert bone_cfg["train"]["val_every"] == 1 and bone_cfg["train"]["patience"] == 30
    assert bone_cfg["model"]["inference"] == {"mode": "full_view", "patch_size": [256, 256], "stride": [128, 128]}
    joint_cfg = json.loads((baselines_cfg / "joint_unet.json").read_text(encoding="utf-8"))
    assert joint_cfg["paths"]["patient_folds"] == "datasets/folds/patient_folds.csv"


def test_multitask_bone_ignore_masking_and_loss(monkeypatch):
    import json
    import numpy as np

    torch = pytest.importorskip("torch")
    pytest.importorskip("batchgenerators")
    import evaluate_run

    spec = cv_common.load_spec()
    manual = evaluate_run.manual_views(cv_common.path_of(spec, "patient_folds"))
    assert ("bs80k_0001", "anterior") in manual and ("bs80k_0001", "posterior") not in manual
    assert ("bs80k_3216", "anterior") not in manual and ("bs80k_3216", "posterior") not in manual
    monkeypatch.syspath_prepend(str(cv_common.path_of(spec, "nnunet_repo")))
    from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
    from nnunetv2.training.nnUNetTrainer.cv_settings import load_bone_ignore_map
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMultiTask import nnUNetTrainerMultiTask
    from nnunetv2.utilities.multitask_dataset import sample_multitask_foreground_locations

    dataset_json = json.loads(
        (cv_common.path_of(spec, "nnunet_preprocessed") / "Dataset260_BS80KLesionBoneMT" / "dataset.json").read_text()
    )
    seg = np.zeros((4, 1, 8, 8), dtype=np.int16)
    seg[0, 0, 2, 2] = 2
    seg[2, 0, :, :] = 13  # ignored anterior skeleton view must never appear in foreground sampling
    seg[3, 0, 4, 4] = 5   # manual posterior skeleton region
    locs = sample_multitask_foreground_locations(seg, dataset_json, min_num_samples=10)
    assert ("bone", 13) not in locs
    assert len(locs[("bone", 5)]) == 1

    ignore_map = load_bone_ignore_map(cv_common.path_of(spec, "patient_folds"))
    dummy = object.__new__(nnUNetTrainerMultiTask)
    dummy.bone_ignore_map = ignore_map
    dummy.views = ["anterior", "posterior"]
    dummy._task_ignore_label = lambda task: 13 if task == "bone" else None
    bone_lvl0 = torch.zeros((2, 2, 4, 4), dtype=torch.int16)
    bone_lvl1 = torch.zeros((2, 2, 2, 2), dtype=torch.int16)
    masked = dummy._apply_bone_ignore_flags({"bone": [bone_lvl0, bone_lvl1]}, ["bs80k_0001", "bs80k_0003"])
    assert (masked["bone"][0][0, 0] == 0).all()
    assert (masked["bone"][0][0, 1] == 13).all()
    assert (masked["bone"][0][1] == 13).all()
    assert (masked["bone"][1][1] == 13).all()

    loss_fn = DC_and_CE_loss({"batch_dice": True, "smooth": 1e-5, "do_bg": False, "ddp": False}, {}, ignore_label=13,
                             dice_class=MemoryEfficientSoftDiceLoss)
    logits = torch.randn((2, 13, 4, 4), requires_grad=True)
    all_ignored = torch.full((2, 1, 4, 4), 13, dtype=torch.long)
    out = loss_fn(logits, all_ignored)
    assert float(out.item()) == 0.0 and torch.isfinite(out)
    out.backward()
    assert torch.all(logits.grad == 0)
