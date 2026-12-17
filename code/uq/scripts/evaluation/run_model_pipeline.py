"""Rerun the full downstream pipeline against an already-trained checkpoint: inference, segmentation
metrics, external classification, UQ scoring, and XAI saliency. No retraining anywhere in this file.

wbbs_lguq's own __init__ imports torch unconditionally, and that package's own venv has none - run
this from either backend venv (both have wbbs_lguq editable-installed plus their own torch), not from
segmentation_uncertainty_quantification's own directory:

    cd repositories/nnunetv2_multitask
    uv run python ../segmentation_uncertainty_quantification/scripts/evaluation/run_model_pipeline.py --model nnunet_late
    uv run python ../segmentation_uncertainty_quantification/scripts/evaluation/run_model_pipeline.py --all
    uv run python ../segmentation_uncertainty_quantification/scripts/evaluation/run_model_pipeline.py --model nnunet_mid --stages xai

Wires together existing, unchanged stage scripts - this adds no new analysis logic, only sequencing.
Every stage always overwrites its own output, matching each underlying script's own behavior; use
--model to target one at a time when the point is refreshing something specific rather than everything.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from wbbs_lguq import registry, runlog
from wbbs_lguq.integrations.nnunet_wbbs import default_wbbs_model_specs
from wbbs_lguq.integrations.segformer_wbbs import default_segformer_model_specs
from wbbs_lguq.paths import NNUNET_REPO, SEGFORMER_REPO

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
EVAL_PS1_DIR = NNUNET_REPO / "scripts" / "evaluation"
EXTERNAL_CLASSIFICATION_SCRIPT = PACKAGE_ROOT / "scripts" / "data" / "run_external_classification.py"
XAI_SCRIPT = PACKAGE_ROOT / "scripts" / "analysis" / "run_xai_saliency.py"

# The 14 real checkpoints, one canonical registry name each. registry.py carries 18 names; 4 are pure
# aliases for one of these checkpoints each (nnunet_multihead=nnunet_late, nnunet_multidecoder=
# nnunet_early, segformer_multihead=segformer_late, segformer_multidecoder=segformer_early). The
# *_late/*_early spelling is used here to match what's already on disk under metrics/,
# uncertainty_quantification/, and analyses/visualizations/xai/ (the *_multihead/*_multidecoder
# spelling has no output anywhere) and fission_point_comparison.py's own MODEL_ORDER.
CANONICAL_MODELS: tuple[tuple[str, str], ...] = (
    ("nnunet", "nnunet_single"),
    ("nnunet", "nnunetcbam_single"),
    ("nnunet", "nnunet_late"),
    ("nnunet", "nnunetcbam_multihead"),
    ("nnunet", "nnunet_early"),
    ("nnunet", "nnunetcbam_multidecoder"),
    ("nnunet", "nnunet_earlymid"),
    ("nnunet", "nnunetcbam_earlymid"),
    ("nnunet", "nnunet_mid"),
    ("nnunet", "nnunetcbam_mid"),
    ("segformer", "segformer_single"),
    ("segformer", "segformer_late"),
    ("segformer", "segformer_early"),
    ("segformer", "segformer_mid"),
)
STAGE_CHOICES = ("inference", "external-classification", "uq-scoring", "xai")
EXTERNAL_CLASSIFICATION_DATASETS = ("iicsuna582", "libs160k")

log = runlog.configure(__file__)


def run_step(cmd: list[str], *, label: str) -> None:
    """Stream one subprocess live and stop the whole pipeline on a nonzero exit code. No pipe
    anywhere in this module: a `| tail` masking a real crash's exit code is exactly the bug that
    once made a crashed stage look like a clean run in this project."""
    log.info(f"--- {label} ---")
    log.info("$ " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        log.error(f"{label} failed with exit code {result.returncode}")
        raise SystemExit(result.returncode)


def _powershell_args(script: Path, params: dict[str, object]) -> list[str]:
    cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    for key, value in params.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f"-{key}")  # PowerShell [switch]: presence-only, no value token
            continue
        cmd += [f"-{key}", str(value)]
    return cmd


def _uv_module(repo: Path, module: str, args: list[str]) -> list[str]:
    return ["uv", "run", "--directory", str(repo), "python", "-m", module, *args]


def _uv_script(repo: Path, script: Path, args: list[str]) -> list[str]:
    return ["uv", "run", "--directory", str(repo), "python", str(script), *args]


def _nnunet_ps1_params(name: str, *, device: str, checkpoint: str | None) -> dict[str, object]:
    spec = {spec.name: spec for spec in default_wbbs_model_specs()}[name]
    trainer, plan, _config = spec.trainer_name.split("__")
    dataset_id = spec.dataset_name.split("_", 1)[0].removeprefix("Dataset")
    params: dict[str, object] = {"DatasetId": dataset_id, "DatasetName": spec.dataset_name,
                                  "PlanName": plan, "TrainerName": trainer,
                                  "ModelRegistryName": name, "Device": device}
    if checkpoint:
        params["Checkpoint"] = checkpoint
    return params


def _segformer_ps1_params(name: str, *, has_bone_head: bool, device: str,
                           checkpoint: str | None) -> dict[str, object]:
    spec = {spec.name: spec for spec in default_segformer_model_specs()}[name]
    params: dict[str, object] = {"RunName": spec.run_name, "ModelRegistryName": name,
                                  "Device": device, "Multitask": has_bone_head}
    if checkpoint:
        params["Checkpoint"] = checkpoint
    return params


def stage_inference(backend: str, name: str, entry: registry.ModelEntry, *, device: str,
                     checkpoint: str | None) -> None:
    """Bundles the user's first two asks (run inferences, run metrics calculation): both existing
    per-backend wrappers already predict then evaluate in one call."""
    if backend == "nnunet":
        script = EVAL_PS1_DIR / "evaluate_test_split.ps1"
        params = _nnunet_ps1_params(name, device=device, checkpoint=checkpoint)
    else:
        script = EVAL_PS1_DIR / "evaluate_segformer_test_split.ps1"
        params = _segformer_ps1_params(name, has_bone_head=entry.has_bone_head, device=device,
                                        checkpoint=checkpoint)
    run_step(_powershell_args(script, params), label=f"inference+metrics ({backend}/{name})")


def stage_external_classification(backend: str, name: str, repo: Path) -> None:
    run_step(_uv_script(repo, EXTERNAL_CLASSIFICATION_SCRIPT,
                         ["--stage", "score-validation", "--backend", backend, "--models", name]),
             label=f"external classification: score-validation ({backend}/{name})")
    run_step(_uv_script(repo, EXTERNAL_CLASSIFICATION_SCRIPT,
                         ["--stage", "score", "--backend", backend, "--models", name,
                          "--datasets", *EXTERNAL_CLASSIFICATION_DATASETS]),
             label=f"external classification: score ({backend}/{name})")


def stage_uq_scoring(backend: str, name: str, repo: Path) -> None:
    run_step(_uv_module(repo, "wbbs_lguq.evaluation.scoring_run",
                         ["--backend", backend, "--models", name, "--splits", "val", "test"]),
             label=f"UQ scoring ({backend}/{name})")


def stage_xai(backend: str, name: str, repo: Path, *, max_cases: int) -> None:
    for view in ("anterior", "posterior"):
        run_step(_uv_script(repo, XAI_SCRIPT,
                             ["--backend", backend, "--model", name, "--view", view,
                              "--split", "test", "--max-cases", str(max_cases)]),
                 label=f"XAI ({backend}/{name}/{view})")


def stage_external_classification_evaluate() -> None:
    """Always nnunetv2_multitask's venv: evaluate()'s roc_auc() needs scipy.stats.rankdata, which
    segformer_multitask's venv does not have (confirmed by reading the import, not assumed)."""
    run_step(_uv_script(NNUNET_REPO, EXTERNAL_CLASSIFICATION_SCRIPT, ["--stage", "evaluate"]),
             label="external classification: evaluate (aggregate)")


def stage_fission_point_comparison() -> None:
    """No scipy anywhere in this call path - numpy + wbbs_lguq only, so either venv would work;
    reuses nnunetv2_multitask's purely so both trailing aggregate steps share one venv."""
    run_step(_uv_module(NNUNET_REPO, "wbbs_lguq.evaluation.fission_point_comparison", []),
             label="fission-point comparison (aggregate)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    canonical_names = [name for _, name in CANONICAL_MODELS]
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", nargs="+", choices=canonical_names, metavar="NAME")
    group.add_argument("--all", action="store_true", help="Every one of the 14 canonical models.")
    parser.add_argument("--stages", nargs="+", default=list(STAGE_CHOICES), choices=STAGE_CHOICES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default=None,
                         help="Override the checkpoint filename (default: each stage's own default).")
    parser.add_argument("--xai-max-cases", type=int, default=1)
    parser.add_argument("--skip-external-classification-evaluate", action="store_true")
    parser.add_argument("--skip-fission-point-comparison", action="store_true")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    if args.all:
        selected = list(CANONICAL_MODELS)
    else:
        by_name = {name: backend for backend, name in CANONICAL_MODELS}
        selected = [(by_name[name], name) for name in args.model]

    ran_a_fission_point_model = False
    for backend, name in selected:
        entry = registry.get(backend, name)
        repo = NNUNET_REPO if backend == "nnunet" else SEGFORMER_REPO
        log.info(f"=== {backend}/{name} ===")
        if "inference" in args.stages:
            stage_inference(backend, name, entry, device=args.device, checkpoint=args.checkpoint)
        if "external-classification" in args.stages:
            stage_external_classification(backend, name, repo)
        if "uq-scoring" in args.stages:
            stage_uq_scoring(backend, name, repo)
        if "xai" in args.stages:
            stage_xai(backend, name, repo, max_cases=args.xai_max_cases)
        # has_bone_head is exactly registry.py's own test for "belongs in the fission-point table" -
        # the 3 single-task models are the only False entries (test_only_the_bone_capable_models_
        # declare_a_bone_head), and every fission-point model has a bone head.
        ran_a_fission_point_model = ran_a_fission_point_model or entry.has_bone_head

    if not args.skip_external_classification_evaluate:
        stage_external_classification_evaluate()
    if ran_a_fission_point_model and not args.skip_fission_point_comparison:
        stage_fission_point_comparison()

    log.info("done")


if __name__ == "__main__":
    main()
