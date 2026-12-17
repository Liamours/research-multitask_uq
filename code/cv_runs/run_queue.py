"""Run the active SOTA baselines, sequentially and resumably. Use --dry-run to preview."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_common import ROOT, SPEC, final_checkpoint, load_spec, load_split_plan, model_dir, nnunet_environment, path_of, run_id, validate_folds



def training_environment(spec: dict, smoke: bool) -> dict:
    """Every run setting the trainer reads, from the spec (the smoke values replace the training ones under --smoke)."""
    training = spec["training"] | (
        {"epochs": spec["queue"]["smoke"]["epochs"], "iterations_per_epoch": spec["queue"]["smoke"]["iterations_per_epoch"],
         "validation_iterations_per_epoch": spec["queue"]["smoke"]["validation_iterations_per_epoch"]} if smoke else {})
    return {"WBBS_EPOCHS": str(training["epochs"]), "WBBS_ITERS": str(training["iterations_per_epoch"]),
            "WBBS_VAL_ITERS": str(training["validation_iterations_per_epoch"]), "WBBS_WARM_START_FILE": training["warm_start_file"],
            "nnUNet_n_proc_DA": str(spec["queue"]["augmentation_workers"])}


def job_order(spec: dict, models, folds, seeds) -> list[tuple[str, int, int]]:
    """Order jobs from the audited seven-setting split plan: first-stage folds, remaining five-fold settings, then fold-0 seed robustness."""
    queue = spec["queue"]
    settings = load_split_plan(spec)["settings"]
    first_folds = set(queue["first_stage_folds"])
    ordered = (
        [s for s in settings if s["five_fold"] and s["fold"] in first_folds]
        + [s for s in settings if s["five_fold"] and s["fold"] not in first_folds]
        + [s for s in settings if not s["five_fold"] and s["three_seed"]]
    )
    jobs = []
    for entry in ordered:
        fold, seed = entry["fold"], entry["training_seed"]
        if seed not in seeds or fold not in folds:
            continue
        group = list(queue["model_order"])
        if (fold, seed) == (queue["control_fold"], queue["control_seed"]):
            group.extend(queue["control_models"])
        if (fold, seed) == (spec["sota"]["fold"], spec["sota"]["seed"]):
            group.extend(spec["sota"]["models"])
        jobs.extend((model, fold, seed) for model in group if model in models)
    return jobs


def active_jobs(spec: dict) -> list[tuple[str, int, int]]:
    sota = spec["sota"]
    return [(model, sota["fold"], sota["seed"]) for model in sota["models"]]


def tidy(spec: dict, model: str, fold: int, seed: int, stage: str) -> None:
    """Free disk on request (--tidy): a finished training needs no checkpoint_latest.pth; once a model is evaluated its checkpoint_final.pth is
    unused, except the single-task CBAM, which its MAUF-Net run reads (kept until that run is evaluated, and always for fold 0 and the first seed,
    the source of the warm-start control). checkpoint_best.pth is always kept. Without --tidy nothing is deleted.
    """
    rules = spec["queue"]["tidy"]
    folder = model_dir(spec, model, seed) / f"fold_{fold}"
    if stage == "trained":
        (folder / "checkpoint_latest.pth").unlink(missing_ok=True)
    elif stage == "evaluated":
        if model in rules["drop_final_for"]:
            (folder / "checkpoint_final.pth").unlink(missing_ok=True)
        source = spec["models"][model].get("needs")
        if source in rules["keep_final_for"] and not (fold == spec["queue"]["control_fold"] and seed == spec["queue"]["control_seed"]):
            (model_dir(spec, source, seed) / f"fold_{fold}" / "checkpoint_final.pth").unlink(missing_ok=True)


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
    temporary.replace(path)


def gpu_busy(spec: dict) -> bool:
    try:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.split()[0]
        return int(used) > spec["queue"]["gpu_busy_mib"]
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError) as error:
        raise SystemExit("Cannot verify a GPU with nvidia-smi. Use a Colab GPU runtime.") from error


def open_log(spec: dict, name: str, tag: str):
    folder = path_of(spec, "log_dir") / tag if tag else path_of(spec, "log_dir")
    folder.mkdir(parents=True, exist_ok=True)
    handle = (folder / f"{name}-{datetime.now():%y%m%d-%H%M}.log").open("a", encoding="utf-8")
    handle.write(f"spec {SPEC.relative_to(ROOT)}\nhost {platform.node()}\ncwd {ROOT}\n")
    handle.flush()
    return handle


def run_logged(command: list[str], log, **options) -> int:
    """Keep the full log on disk and show periodic progress on long Colab runs."""
    print("$", *command, file=log, flush=True)
    last = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", **options) as process:
        for line in process.stdout:
            log.write(line)
            now = time.monotonic()
            if last is None or now - last >= 60:
                log.flush()
                print(line.rstrip(), flush=True)
                last = now
        return process.wait()


def train(spec: dict, model: str, fold: int, seed: int, env: dict, tag: str) -> int:
    m = spec["models"][model]
    name = run_id(model, fold, seed)
    folder = model_dir(spec, model, seed) / f"fold_{fold}"
    if (folder / "checkpoint_final.pth").is_file():
        return 0
    if m.get("needs") and not final_checkpoint(spec, m["needs"], fold, seed).is_file():
        print(f"{name}: warm-start source {m['needs']} of the same fold and seed is missing", flush=True)
        return 3
    command = [sys.executable, "-m", "nnunetv2.run.run_training", str(m["dataset"]), spec["data"]["nnunet_configuration"], str(fold),
               "-tr", m["trainer"], "-p", m["plans"], "-device", spec["queue"]["device"]]
    if (folder / "checkpoint_latest.pth").is_file():
        command.append("--c")
    with open_log(spec, f"{name}-train", tag) as log:
        return run_logged(command, log, env=env)


def evaluate(spec: dict, model: str, fold: int, seed: int, tag: str, smoke: bool) -> int:
    command = [sys.executable, str(Path(__file__).with_name("evaluate_run.py")), "--model", model, "--fold", str(fold), "--seed", str(seed)]
    if tag:
        command += ["--tag", tag]
    if smoke:
        command += ["--limit", str(spec["queue"]["smoke"]["evaluation_cases"])]
    with open_log(spec, f"{run_id(model, fold, seed)}-evaluate", tag) as log:
        return run_logged(command, log, env=nnunet_environment(spec, seed))


def output_dir(spec: dict, model: str) -> Path:
    sota = spec["sota"]
    return path_of(spec, "baselines_root") / model / f"fold_{sota['fold']}-seed_{sota['seed']}"


def sota_inputs(spec: dict, model: str) -> tuple[Path, Path]:
    repo = path_of(spec, "baselines_repo")
    local_cfg = repo / "configs" / f"{model}.json"
    config = local_cfg if local_cfg.is_file() else path_of(spec, "baselines_configs") / f"{model}.json"
    settings = json.loads(config.read_text(encoding="utf-8"))
    pretrained = settings["model"].get("pretrained")
    if pretrained and not (ROOT / pretrained).is_file():
        raise SystemExit(f"Missing {pretrained}. Restore the pretrained weights before running {model}.")
    interpreter = repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not interpreter.is_file():
        raise SystemExit(f"Missing {interpreter}. Run uv sync --locked --project {repo}")
    return interpreter, config


def run_sota(spec: dict, model: str, smoke: bool) -> int:
    interpreter, config = sota_inputs(spec, model)
    repo = path_of(spec, "baselines_repo")
    out_dir = output_dir(spec, model)
    fold, seed = spec["sota"]["fold"], spec["sota"]["seed"]
    command = [str(interpreter), "-m", "bs80k_baselines.train", "--config", str(config),
               "--fold", str(fold), "--seed", str(seed), "--output-dir", str(out_dir)]
    if smoke:
        limits = spec["queue"]["smoke"]
        command += ["--max-cases", str(limits["sota_cases"]), "--epochs", str(limits["sota_epochs"])]
    log_dir = path_of(spec, "log_dir") / ("smoke" if smoke else "")
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{run_id(model, fold, seed)}-{datetime.now():%y%m%d-%H%M}.log").open("a", encoding="utf-8") as log:
        return run_logged(command, log, cwd=repo / "src")


def complete(spec: dict, job: tuple, state: dict) -> bool:
    model, fold, seed = job
    if model in spec["sota"]["models"]:
        return (output_dir(spec, model) / "holdout_summary.json").is_file()
    name = run_id(*job)
    return (state.get(name, {}).get("evaluate") == "done"
            and (path_of(spec, "run_root") / "runs" / name / "summary.json").is_file())


def check_inputs(spec, jobs, table):
    if any(job[0] in spec["models"] for job in jobs):
        from prepare_nnunet_data import split_entries

        raw = path_of(spec, "nnunet_raw") / spec["data"]["raw_dataset_for_evaluation"]
        if not (raw / "dataset.json").is_file():
            raise SystemExit(f"Missing {raw}. Run prepare_nnunet_data.py first.")
    if not path_of(spec, "manifest").is_file():
        raise SystemExit(f"Missing {path_of(spec, 'manifest')}")
    for model in dict.fromkeys(job[0] for job in jobs):
        if model in spec["sota"]["models"]:
            _, config = sota_inputs(spec, model)
            settings = json.loads(config.read_text(encoding="utf-8"))
            source = ROOT / settings["paths"]["dataset_root"]
            required = [source / "data/whole_body-raster-raw",
                        source / "labels/whole_body-lesion-segmentation" / settings["lesion_variant"]]
            if settings.get("bone_variant"):
                required.append(source / "labels/bone_region-segmentation" / settings["bone_variant"])
            for folder in required:
                if not folder.is_dir():
                    raise SystemExit(f"Missing input for {model}: {folder}")
            continue
        settings = spec["models"][model]
        dataset = path_of(spec, "nnunet_preprocessed") / settings["dataset_name"]
        splits = dataset / "splits_final.json"
        if not splits.is_file() or json.loads(splits.read_text(encoding="utf-8")) != split_entries(table):
            raise SystemExit(f"Missing or different folds in {splits}. Run prepare_nnunet_data.py --steps splits")
        plan = json.loads((dataset / f"{settings['plans']}.json").read_text(encoding="utf-8"))
        folder = dataset / plan["configurations"][spec["data"]["nnunet_configuration"]]["data_identifier"]
        expected = spec["data"]["cases"] * spec["data"]["files_per_preprocessed_case"]
        if not folder.is_dir() or sum(f.is_file() for f in folder.iterdir()) != expected:
            raise SystemExit(f"Missing or incomplete {folder}. Run prepare_nnunet_data.py first.")


def execute(spec, jobs, smoke, dry_run, skip_evaluation=False, clean=False):
    tag = "smoke" if smoke else ""
    table = validate_folds(spec)
    only_sota = all(job[0] in spec["sota"]["models"] for job in jobs)
    root = path_of(spec, "baselines_root" if only_sota else "run_root")
    state_file = root / "queue_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    print(f"{len(jobs)} jobs, results {root}, smoke {smoke}", flush=True)
    pending = [job for job in jobs if not complete(spec, job, state)
               and not (skip_evaluation and state.get(run_id(*job), {}).get("train") == "done")]
    if dry_run:
        for i, job in enumerate(jobs, 1):
            model = job[0]
            block = "E3" if model in spec["sota"]["models"] else "control" if model in spec["queue"]["control_models"] else "E2"
            status = "done" if job not in pending else "evaluate" if state.get(run_id(*job), {}).get("train") == "done" else "todo"
            print(f"{i}/{len(jobs)} {block} {run_id(*job)} {status}")
        return
    frozen = root / "camera_ready.json"
    if frozen.exists() and json.loads(frozen.read_text(encoding="utf-8")) != spec:
        raise SystemExit(f"Run settings changed. Check {frozen} before resuming.")
    if pending:
        check_inputs(spec, pending, table)
        if not frozen.exists():
            write_state(frozen, spec)
    started, finished_seconds = time.time(), []
    for index, (model, fold, seed) in enumerate(pending, 1):
        name = run_id(model, fold, seed)
        entry = state.setdefault(name, {})
        print(f"{index}/{len(pending)} starting {name}", flush=True)
        if shutil.disk_usage(ROOT).free / 2**30 < spec["training"]["min_free_gb"]:
            raise SystemExit(f"stop: less than {spec['training']['min_free_gb']} GB free")
        if gpu_busy(spec):
            raise SystemExit("stop: another job holds the GPU")
        job_start = time.time()
        if model in spec["sota"]["models"]:
            if run_sota(spec, model, smoke) != 0 or not complete(spec, (model, fold, seed), state):
                raise SystemExit(f"stop: {name} failed, see {path_of(spec, 'log_dir')}")
        else:
            env = nnunet_environment(spec, seed) | training_environment(spec, smoke)
            if entry.get("train") != "done":
                code = train(spec, model, fold, seed, env, tag)
                if code != 0:
                    raise SystemExit(f"stop: training of {name} failed with code {code}, see {path_of(spec, 'log_dir')}")
                entry["train"] = "done"
                write_state(state_file, state)
                if clean:
                    tidy(spec, model, fold, seed, "trained")
            if not skip_evaluation:
                code = evaluate(spec, model, fold, seed, tag, smoke)
                if code != 0:
                    raise SystemExit(f"stop: evaluation of {name} failed with code {code}")
                entry["evaluate"] = "done"
                write_state(state_file, state)
                if clean:
                    tidy(spec, model, fold, seed, "evaluated")
        finished_seconds.append(time.time() - job_start)
        remaining = (len(pending) - index) * (sum(finished_seconds) / len(finished_seconds)) / 3600
        print(f"{index}/{len(pending)} {name} done in {finished_seconds[-1] / 60:.1f} min; about {remaining:.1f} h left at this pace", flush=True)
    print(f"queue finished after {(time.time() - started) / 3600:.2f} h", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--all", action="store_true", help="all active SOTA models (default)")
    selectors.add_argument("--models", nargs="+", help="subset of the active SOTA models")
    parser.add_argument("--folds", "--fold", nargs="+", type=int)
    parser.add_argument("--seeds", "--seed", nargs="+", type=int)
    parser.add_argument("--smoke", action="store_true", help="short jobs, separate outputs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = load_spec("smoke" if args.smoke else "")
    sota = spec["sota"]
    if args.folds not in (None, [sota["fold"]]) or args.seeds not in (None, [sota["seed"]]):
        parser.error(f"SOTA uses fold {sota['fold']} and seed {sota['seed']}")
    if args.models and not set(args.models) <= set(sota["models"]):
        parser.error(f"Only SOTA is active. Select from {sota['models']}")
    jobs = [job for job in active_jobs(spec) if not args.models or job[0] in args.models]
    execute(spec, jobs, args.smoke, args.dry_run)


if __name__ == "__main__":
    main()
