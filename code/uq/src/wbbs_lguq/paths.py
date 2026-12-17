"""Every filesystem location this project reads or writes, resolved once.

Before this module existed, 61 scripts each opened with
`WORKSPACE = Path(r"C:\\research\\research-wbbs-multitask_uq")` followed by a `sys.path.insert`, and
27 of them additionally hardcoded the nnU-Net raw directory. That made the tree unrunnable anywhere
else and put 112 absolute paths in front of anyone changing a directory name. A second, related drift
showed up 2026-08-25: `segformer_wbbs.py` and six scripts in `repositories/segformer_multitask/` each hardcoded
their own copy of the weights path independently of this module, so when the roots moved, those seven
copies silently went stale while everything importing from here picked the move up automatically. The
`.env` file below exists so a Python file and a PowerShell script can share the same values without
either hardcoding them.

Import the roots from here instead. Nothing outside this module constructs an absolute path.

Resolution order for every root, workspace included: an actual environment variable, if set; else the
matching `WBBS_*` key in `<workspace>/.env`, if that file and key exist; else the built-in default
derived from this file's own location. `repo/dataset_paths.ps1` reads the same `.env` file and mirrors
the same variable names, so one edit to `.env` moves both the Python and PowerShell tooling together.

The datasets and nnU-Net results live inside the workspace, under `dataset/`. Override that location
with `WBBS_DATA_PARENT`, or any individual root with its own variable.
"""
from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "WORKSPACE", "REPO", "PACKAGE_ROOT", "SCRIPTS", "TESTS", "SRC", "CONTEXT", "DRAFT", "MANUSCRIPT",
    "ANALYSES", "EVALUATIONS", "EXTERNAL_DATASETS", "INFERENCES", "LOGS", "METRICS",
    "VISUALIZATIONS", "WBBS_FILTERING", "WEIGHTS",
    "FIGURES", "FIGURES_MANUSCRIPT", "FIGURES_SUPPLEMENTARY", "FIGURES_CANDIDATES", "FIGURE_MANIFEST",
    "NNUNET_REPO", "SEGFORMER_REPO",
    "DATA_PARENT", "DATASET_ROOT", "NNUNET_ROOT", "NNUNET_RAW", "NNUNET_PREPROCESSED",
    "NNUNET_RESULTS", "NNUNET_LESION_BONE_DATASET", "NNUNET_LESION_ONLY_DATASET", "SEGFORMER_DATA_ROOT",
    "describe", "verify",
]

# Marker files that identify the workspace root, checked when an override is supplied. Only things
# guaranteed present from a fresh clone - the generated top-level roots below (weights/, analyses/,
# etc.) do not exist until something writes to them.
_WORKSPACE_MARKERS = ("AGENTS.md", "repositories")


def _load_dotenv(path: Path) -> None:
    """Set each `KEY=value` line from `path` into the environment, skipping keys already set.

    An actual environment variable always wins; this only fills gaps. Deliberately minimal (no
    quoting, no escapes, no export syntax) since every value here is a plain Windows path - not a
    general-purpose .env parser, just enough for this file's own use.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip()


# `.env` lives at the workspace root, found the same way WORKSPACE's own fallback is: relative to
# this file's fixed location, before any override has been resolved yet - the override itself may be
# one of the values `.env` supplies.
_load_dotenv(Path(__file__).resolve().parents[4] / ".env")


def _env_path(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


def _resolve_workspace() -> Path:
    override = os.environ.get("WBBS_WORKSPACE")
    if override:
        candidate = Path(override).expanduser().resolve()
        missing = [m for m in _WORKSPACE_MARKERS if not (candidate / m).exists()]
        if missing:
            raise RuntimeError(
                f"WBBS_WORKSPACE={candidate} is missing {missing}. Point it at the repository root."
            )
        return candidate
    # <workspace>/repositories/experiments/code/uq/src/wbbs_lguq/paths.py
    return Path(__file__).resolve().parents[4]


WORKSPACE = _resolve_workspace()

REPO = WORKSPACE / "repositories"
PACKAGE_ROOT = REPO / "segmentation_uncertainty_quantification"
SRC = PACKAGE_ROOT / "src"
SCRIPTS = PACKAGE_ROOT / "scripts"
TESTS = PACKAGE_ROOT / "tests"
NNUNET_REPO = REPO / "nnunetv2_multitask"
SEGFORMER_REPO = REPO / "segformer_multitask"

CONTEXT = WORKSPACE / "context"
DRAFT = WORKSPACE / "draft_writing"
MANUSCRIPT = DRAFT / "latex"
MANUSCRIPT_WORD = DRAFT / "word"

# Four top-level roots, one per kind of generated result, siblings of repo/ and dataset/ rather than
# nested under one generic catch-all. Moved out of the former single `output/` folder on 2026-08-25
# specifically because flattening these four together made them hard to tell apart at a glance; see
# `context/experiments/output-directory-restructure.md` for the full before/after mapping.
WEIGHTS = _env_path("WBBS_WEIGHTS_ROOT", WORKSPACE / "weights")
INFERENCES = _env_path("WBBS_INFERENCES_ROOT", WORKSPACE / "inferences")
# Computed model metrics (Dice, AUC, F1, and similar), per run/model, evaluated from a trained
# checkpoint. Added 2026-08-29; distinct from ANALYSES/EVALUATIONS, which holds cross-model comparison
# tables built from these.
METRICS = _env_path("WBBS_METRICS_ROOT", WORKSPACE / "metrics")
# Renamed from `wbbs_filtering` on disk to say plainly what it holds. The Python name stays
# WBBS_FILTERING (an internal identifier, not reader-facing) so the ~46 call sites already importing
# it by that name need no change; only what it resolves to moved.
WBBS_FILTERING = _env_path("WBBS_UQ_ROOT", WORKSPACE / "uncertainty_quantification")

# Everything analysis/reporting-shaped nests under one ANALYSES root instead of being its own
# top-level sibling, since the project owner's own framing groups "figures, csv, or other files"
# together as one kind of result. Scripts that used to write directly under `output/analyses/<name>/`
# now write under `analyses/<name>/` at this same root; EVALUATIONS, FIGURES, and VISUALIZATIONS are
# the three sub-roles specific enough to get their own named subfolder.
ANALYSES = _env_path("WBBS_ANALYSES_ROOT", WORKSPACE / "analyses")
EVALUATIONS = ANALYSES / "evaluations"
VISUALIZATIONS = ANALYSES / "visualizations"

# One directory per script, one timestamped file per run. Working artefacts: a run log records what
# a script did, and is never read by the paper. Its own top-level root, not nested under ANALYSES,
# since a log is debug information about a run, not a result of one.
LOGS = _env_path("WBBS_LOGS_ROOT", WORKSPACE / "logs")

# Manuscript-grade figures. Anything here meets `context/general/figure-standard.md`; anything under
# VISUALIZATIONS is a working artefact with no standard enforced and is never cited by the paper.
FIGURES = ANALYSES / "figures"
FIGURES_MANUSCRIPT = FIGURES / "manuscript"
FIGURES_SUPPLEMENTARY = FIGURES / "supplementary"
FIGURES_CANDIDATES = FIGURES / "candidates"
FIGURE_MANIFEST = FIGURES / "figure-manifest.json"

# Consolidated under dataset/ so nothing this repo depends on lives outside it.
DATA_PARENT = _env_path("WBBS_DATA_PARENT", WORKSPACE / "dataset")
DATASET_ROOT = _env_path("WBBS_DATASET_ROOT", DATA_PARENT / "source")
NNUNET_ROOT = _env_path("WBBS_NNUNET_ROOT", DATA_PARENT / "nnunet")
NNUNET_RAW = NNUNET_ROOT / "nnUNet_raw"
NNUNET_PREPROCESSED = NNUNET_ROOT / "nnUNet_preprocessed"
# Moved out from under NNUNET_ROOT 2026-08-26: trained checkpoints are compute output, not dataset
# scaffolding, and don't belong inside dataset/ alongside the regenerable raw/preprocessed trees â€”
# see context/dataset/naming-and-format-protocol.md. Still nnU-Net's own DatasetNNN_Name layout
# underneath, just rooted at WEIGHTS instead.
NNUNET_RESULTS = _env_path("WBBS_NNUNET_RESULTS_ROOT", WEIGHTS / "nnunet")
NNUNET_LESION_BONE_DATASET = NNUNET_RAW / "Dataset260_BS80KLesionBoneMT"
NNUNET_LESION_ONLY_DATASET = NNUNET_RAW / "Dataset261_BS80KLesionOnly"
SEGFORMER_DATA_ROOT = _env_path("WBBS_SEGFORMER_ROOT", DATA_PARENT / "segformer")
# Prepared copies of comparison datasets that are not this project's own BS-80K data (IICSUNA-582,
# LIBS-160K, SynthWBS-1K), used only for external generalization testing. Dataset-shaped content
# (images, labels, manifests), so it lives under DATA_PARENT alongside the others even though a
# script produces it, rather than under ANALYSES with the rest of that script's outputs.
EXTERNAL_DATASETS = DATA_PARENT / "external_datasets"


def describe() -> dict[str, Path]:
    """Every exported root, for printing at the top of a run log."""
    return {name: value for name in __all__
            if isinstance(value := globals()[name], Path)}


def verify(external: bool = False) -> list[str]:
    """Return the names of roots that do not exist. Empty means everything resolved.

    `external` also checks the dataset and nnU-Net locations, which a machine holding only the code
    will not have.
    """
    internal = {n: p for n, p in describe().items()
                if not n.startswith(("DATA_", "DATASET_", "NNUNET_R", "NNUNET_P", "NNUNET_L",
                                     "SEGFORMER_DATA", "EXTERNAL_D"))}
    checked = describe() if external else internal
    return sorted(name for name, path in checked.items() if not path.exists())
