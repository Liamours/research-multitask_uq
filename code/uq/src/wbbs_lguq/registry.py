"""The nine trained models, in one place.

The ablation is a 3x2 nnU-Net grid plus a 3-run SegFormer grid with no CBAM cross. Registry names
are used in code, prose names in documents, per `context/general/session-coordination.md`.

Naming convention (2026-08-25): `{model}_{task}`. `model` is `nnunet`, `nnunetcbam`, or `segformer`
(CBAM only ever crosses with nnU-Net, so it lives in this one axis rather than a separate flag baked
into the name). `task` is `single`, `multihead`, or `multidecoder` today; `earlymid`/`mid` join once
those fission points are trained. Names are globally unique across backends by construction, so
`slug` is just `name` unmodified; the pair `(backend, name)` remains the identity key regardless.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal

__all__ = ["ModelEntry", "MODELS", "MODEL_KEYS", "Backend", "Architecture",
           "get", "by_backend", "by_architecture", "prose_name", "filtering_directory_name"]

Backend = Literal["nnunet", "segformer"]
Architecture = Literal[
    "single-task", "multi-task-head", "multi-task-decoder",
    "multi-task-early-mid-fission", "multi-task-mid-fission",
]


@dataclass(frozen=True)
class ModelEntry:
    backend: Backend
    name: str
    prose: str
    architecture: Architecture
    uses_cbam: bool
    has_bone_head: bool

    @property
    def key(self) -> tuple[str, str]:
        return (self.backend, self.name)

    @property
    def slug(self) -> str:
        """Filename/directory-safe identifier. `name` is already globally unique, so this is just
        `name` - kept as its own property so callers don't need to know that."""
        return self.name


MODELS: tuple[ModelEntry, ...] = (
    ModelEntry("nnunet", "nnunet_single", "nnU-Net, single-task",
               "single-task", False, False),
    ModelEntry("nnunet", "nnunetcbam_single", "nnU-Net + CBAM, single-task",
               "single-task", True, False),
    ModelEntry("nnunet", "nnunet_multihead", "nnU-Net, multi-task-head",
               "multi-task-head", False, True),
    # Alias for the same checkpoint, see nnunet_wbbs.py's matching entry for why both names exist.
    ModelEntry("nnunet", "nnunet_late", "nnU-Net, Late Fission",
               "multi-task-head", False, True),
    ModelEntry("nnunet", "nnunetcbam_multihead", "nnU-Net + CBAM, multi-task-head",
               "multi-task-head", True, True),
    ModelEntry("nnunet", "nnunet_multidecoder", "nnU-Net, multi-task-decoder",
               "multi-task-decoder", False, True),
    # Alias for the same checkpoint, see nnunet_wbbs.py's matching entry.
    ModelEntry("nnunet", "nnunet_early", "nnU-Net, Early Fission",
               "multi-task-decoder", False, True),
    ModelEntry("nnunet", "nnunetcbam_multidecoder", "nnU-Net + CBAM, multi-task-decoder",
               "multi-task-decoder", True, True),
    ModelEntry("nnunet", "nnunet_earlymid", "nnU-Net, Early-Mid Fission",
               "multi-task-early-mid-fission", False, True),
    ModelEntry("nnunet", "nnunetcbam_earlymid", "nnU-Net + CBAM, Early-Mid Fission",
               "multi-task-early-mid-fission", True, True),
    ModelEntry("nnunet", "nnunet_mid", "nnU-Net, Mid Fission",
               "multi-task-mid-fission", False, True),
    ModelEntry("nnunet", "nnunetcbam_mid", "nnU-Net + CBAM, Mid Fission",
               "multi-task-mid-fission", True, True),
    ModelEntry("segformer", "segformer_single", "SegFormer, single-task",
               "single-task", False, False),
    ModelEntry("segformer", "segformer_multihead", "SegFormer, multi-task-head",
               "multi-task-head", False, True),
    # Alias for the same checkpoint, see segformer_wbbs.py's matching entry.
    ModelEntry("segformer", "segformer_late", "SegFormer, Late Fission",
               "multi-task-head", False, True),
    ModelEntry("segformer", "segformer_multidecoder", "SegFormer, multi-task-decoder",
               "multi-task-decoder", False, True),
    # Alias for the same checkpoint, see segformer_wbbs.py's matching entry.
    ModelEntry("segformer", "segformer_early", "SegFormer, Early Fission",
               "multi-task-decoder", False, True),
    # Middle Fission (dual_fuse); reuses multi-task-mid-fission per intent.md's own definition -
    # Hickson et al.'s "share all but the last decoder block" makes this the same category as
    # nnU-Net's Mid Fission, not a distinct architecture literal.
    ModelEntry("segformer", "segformer_mid", "SegFormer, Middle Fission",
               "multi-task-mid-fission", False, True),
)

MODEL_KEYS: tuple[tuple[str, str], ...] = tuple(entry.key for entry in MODELS)

_BY_KEY = {entry.key: entry for entry in MODELS}


def get(backend: str, name: str) -> ModelEntry:
    try:
        return _BY_KEY[(backend, name)]
    except KeyError:
        raise KeyError(f"No model {(backend, name)!r}. Known: {list(MODEL_KEYS)}") from None


def by_backend(backend: str) -> Iterator[ModelEntry]:
    return (entry for entry in MODELS if entry.backend == backend)


def by_architecture(architecture: str) -> Iterator[ModelEntry]:
    return (entry for entry in MODELS if entry.architecture == architecture)


def prose_name(backend: str, name: str) -> str:
    return get(backend, name).prose


def filtering_directory_name(backend: str, name: str) -> str:
    """Directory name under `output/wbbs_filtering/` for one model. Since the 2026-08-25 renaming,
    `name` is already backend-prefixed and globally unique, so this is equivalent to `entry.slug`."""
    return get(backend, name).name
