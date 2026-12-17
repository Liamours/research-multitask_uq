"""Every filesystem location this project reads or writes, resolved once via root PATHS.yaml.

Resolution order:
1. Specific WBBS_* environment variable, if set.
2. Root PATHS.yaml private bridge (via experiments/code/paths_bridge.py).

Import roots from here so no caller hardcodes machine-specific or pre-consolidation folder layouts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[3])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from paths_bridge import load_paths  # noqa: E402

__all__ = [
    "PATHS", "WORKSPACE", "REPO", "EXPERIMENTS", "PACKAGE_ROOT", "SCRIPTS", "TESTS", "SRC", "CONTEXT", "DRAFT",
    "MANUSCRIPT", "MANUSCRIPTS", "ANALYSES", "EVALUATIONS", "EXTERNAL_DATASETS", "INFERENCES", "LOGS", "METRICS",
    "VISUALIZATIONS", "WBBS_FILTERING", "WEIGHTS", "FIGURES", "FIGURES_MANUSCRIPT", "FIGURES_SUPPLEMENTARY",
    "FIGURES_CANDIDATES", "FIGURE_MANIFEST", "NNUNET_REPO", "SEGFORMER_REPO", "DATA_PARENT", "DATASET_ROOT",
    "NNUNET_ROOT", "NNUNET_RAW", "NNUNET_PREPROCESSED", "NNUNET_RESULTS", "NNUNET_LESION_BONE_DATASET",
    "NNUNET_LESION_ONLY_DATASET", "SEGFORMER_DATA_ROOT", "describe", "verify",
]


def _env_path(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


PATHS = load_paths(start=Path(__file__).resolve())
WORKSPACE = _env_path("WBBS_WORKSPACE", PATHS["root"])

REPO = PATHS["repositories"]
EXPERIMENTS = REPO / "experiments"
PACKAGE_ROOT = EXPERIMENTS / "code" / "uq"
SRC = PACKAGE_ROOT / "src"
SCRIPTS = PACKAGE_ROOT / "scripts"
TESTS = EXPERIMENTS / "tests" / "uq"
NNUNET_REPO = EXPERIMENTS / "code" / "nnunetv2_multitask"
SEGFORMER_REPO = EXPERIMENTS / "code" / "segformer_multitask"

CONTEXT = PATHS["wiki"]
DRAFT = REPO / "draft_writing"
MANUSCRIPTS = PATHS["manuscripts"]
MANUSCRIPT = DRAFT
MANUSCRIPT_WORD = MANUSCRIPTS / "word"

RESULTS_ROOT = PATHS["results"]
WEIGHTS = _env_path("WBBS_WEIGHTS_ROOT", RESULTS_ROOT / "weights")
INFERENCES = _env_path("WBBS_INFERENCES_ROOT", RESULTS_ROOT / "inferences")
METRICS = _env_path("WBBS_METRICS_ROOT", RESULTS_ROOT / "metrics")
WBBS_FILTERING = _env_path("WBBS_UQ_ROOT", RESULTS_ROOT / "uncertainty_quantification")
ANALYSES = _env_path("WBBS_ANALYSES_ROOT", RESULTS_ROOT / "analyses")
EVALUATIONS = ANALYSES / "evaluations"
VISUALIZATIONS = ANALYSES / "visualizations"
LOGS = _env_path("WBBS_LOGS_ROOT", PATHS["logs"])

FIGURES = ANALYSES / "figures"
FIGURES_MANUSCRIPT = FIGURES / "manuscript"
FIGURES_SUPPLEMENTARY = FIGURES / "supplementary"
FIGURES_CANDIDATES = FIGURES / "candidates"
FIGURE_MANIFEST = FIGURES / "figure-manifest.json"

DATA_PARENT = _env_path("WBBS_DATA_PARENT", PATHS["datasets"])
DATASET_ROOT = _env_path("WBBS_DATASET_ROOT", DATA_PARENT / "source")
NNUNET_ROOT = _env_path("WBBS_NNUNET_ROOT", DATA_PARENT / "nnunet")
NNUNET_RAW = NNUNET_ROOT / "nnUNet_raw"
NNUNET_PREPROCESSED = NNUNET_ROOT / "nnUNet_preprocessed"
NNUNET_RESULTS = _env_path("WBBS_NNUNET_RESULTS_ROOT", WEIGHTS / "nnunet")
NNUNET_LESION_BONE_DATASET = NNUNET_RAW / "Dataset260_BS80KLesionBoneMT"
NNUNET_LESION_ONLY_DATASET = NNUNET_RAW / "Dataset261_BS80KLesionOnly"
SEGFORMER_DATA_ROOT = _env_path("WBBS_SEGFORMER_ROOT", DATA_PARENT / "segformer")
EXTERNAL_DATASETS = DATA_PARENT / "external_datasets"


def describe() -> dict[str, Path]:
    """Every exported root, for printing at the top of a run log."""
    return {name: value for name in __all__ if isinstance(value := globals()[name], Path)}


def verify(external: bool = False) -> list[str]:
    """Return the names of roots that do not exist. Empty means everything resolved."""
    internal = {
        n: p
        for n, p in describe().items()
        if not n.startswith(("DATA_", "DATASET_", "NNUNET_R", "NNUNET_P", "NNUNET_L", "SEGFORMER_DATA", "EXTERNAL_D"))
    }
    checked = describe() if external else internal
    return sorted(name for name, path in checked.items() if not path.exists())
