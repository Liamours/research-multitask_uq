"""Single entry point so analysis scripts can target either the nnU-Net or SegFormer WBBS models
through one call, instead of importing backend-specific loading/adapter code directly.

Scope: only lesion-level analyses are generalized here (Grad-CAM, local gradient UQ-vs-Grad-CAM
agreement, mask correlation). All three SegFormer checkpoints are trained and load through this
dispatcher, but there is still no bone-adapter equivalent of ``WBBSBoneAdapter``, so bone-dependent
analyses (the island/hole check, ECE-by-region bucketing, region-bias) stay nnU-Net-only. Both
multi-task runs do emit ``task_b_logits`` (13 bone classes), so a SegFormer bone adapter is now
buildable; it just has not been built or validated here.

The two backends differ in more than just "which model class": nnU-Net channel-stacks paired views
and pads to a shared size (``prepare_wbbs_pair`` + ``crop_hw``), while this project's SegFormer
models resize each view independently and concatenate along image width, with no crop step at all
(see ``segformer_wbbs.py``'s module docstring). ``resolve_lesion_model`` hides that difference
behind one ``prepare(anterior_path, posterior_path) -> image tensor`` closure per backend, so a
script written against this module doesn't need to know which one it's running against.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from wbbs_lguq.paths import SEGFORMER_REPO

Backend = Literal["nnunet", "segformer"]
View = Literal["anterior", "posterior"]
LesionTarget = Literal["any", "benign", "malignant"]

SEGFORMER_REPOSITORY_ROOT = SEGFORMER_REPO

# Registered models with no bone head at all: the lesion-only nnU-Net pair and SegFormer's
# single-task run. Asking these for bone is a caller error, not a missing-file condition.
LESION_ONLY_MODELS: dict[str, frozenset[str]] = {
    "nnunet": frozenset({"nnunet_single", "nnunetcbam_single"}),
    "segformer": frozenset({"segformer_single"}),
}


@dataclass
class ResolvedLesionModel:
    """A loaded model plus a lesion adapter plus a preprocessing closure, all for one backend.

    ``adapter`` exposes the shared interface every script in this batch already relies on:
    ``.forward(image)``, ``.probabilities(logits)``, ``.target_modules()``, ``.positive_class_index``.
    ``prepare`` takes the two view image paths and returns a batched tensor ready for
    ``adapter.forward``; for nnU-Net it also sets ``adapter.crop_hw`` as a side effect, since that
    backend needs it and SegFormer doesn't.

    :func:`resolve_bone_model` returns this same container, with a bone adapter in ``adapter``, so
    a caller written against the lesion interface works unchanged for bone.
    """

    backend: Backend
    model: nn.Module
    adapter: object
    prepare: Callable[[Path, Path], Tensor]


def _require_bone_capable(backend: Backend, model_name: str) -> None:
    lesion_only = LESION_ONLY_MODELS.get(backend, frozenset())
    if model_name in lesion_only:
        raise ValueError(
            f"{backend} model {model_name!r} is lesion-only and has no bone head, so bone "
            f"analyses cannot run against it. Bone-capable {backend} models: "
            f"{sorted(_bone_capable_names(backend))}."
        )


def _bone_capable_names(backend: Backend) -> set[str]:
    if backend == "nnunet":
        from wbbs_lguq.integrations.nnunet_wbbs import default_wbbs_model_specs

        names = {spec.name for spec in default_wbbs_model_specs()}
    elif backend == "segformer":
        from wbbs_lguq.integrations.segformer_wbbs import default_segformer_model_specs

        names = {spec.name for spec in default_segformer_model_specs()}
    else:
        raise ValueError(f"Unknown backend {backend!r}. Expected 'nnunet' or 'segformer'.")
    return names - LESION_ONLY_MODELS.get(backend, frozenset())


def resolve_lesion_model(
    backend: Backend,
    model_name: str,
    view: View,
    lesion_target: LesionTarget,
    device: torch.device,
) -> ResolvedLesionModel:
    """Load one model and its lesion adapter for either backend by name.

    ``model_name`` is backend-specific: nnU-Net's six names are ``nnunet_single``,
    ``nnunetcbam_single``, ``nnunet_multihead``, ``nnunetcbam_multihead``, ``nnunet_multidecoder``,
    ``nnunetcbam_multidecoder`` (see ``nnunet_wbbs.default_wbbs_model_specs``); SegFormer's three are
    ``segformer_single``, ``segformer_multihead``, ``segformer_multidecoder`` (see
    ``segformer_wbbs.default_segformer_model_specs``). All three SegFormer runs are trained.
    """

    if backend == "nnunet":
        from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter

        return _resolve_nnunet(
            model_name,
            lambda model: WBBSLesionAdapter(model, view=view, lesion_target=lesion_target),
            device,
        )
    if backend == "segformer":
        from wbbs_lguq.integrations.segformer_wbbs import WBBSSegFormerLesionAdapter

        return _resolve_segformer(
            model_name,
            lambda model, task_mode: WBBSSegFormerLesionAdapter(
                model, task_mode=task_mode, view=view, lesion_target=lesion_target
            ),
            device,
        )
    raise ValueError(f"Unknown backend {backend!r}. Expected 'nnunet' or 'segformer'.")


def _read_grayscale(path: Path) -> Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())


def _resolve_nnunet(model_name: str, adapter_factory: Callable[[nn.Module], object], device: torch.device) -> ResolvedLesionModel:
    from wbbs_lguq.integrations.nnunet_wbbs import (
        get_wbbs_model_spec,
        load_wbbs_nnunet_model,
        prepare_wbbs_pair,
    )

    spec = get_wbbs_model_spec(model_name)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    adapter = adapter_factory(model)

    def prepare(anterior_path: Path, posterior_path: Path) -> Tensor:
        anterior = _read_grayscale(anterior_path)
        posterior = _read_grayscale(posterior_path)
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        adapter.crop_hw = prepared.original_hw
        return prepared.image

    return ResolvedLesionModel(backend="nnunet", model=model, adapter=adapter, prepare=prepare)


def _resolve_segformer(model_name: str, adapter_factory: Callable[[nn.Module, str], object], device: torch.device) -> ResolvedLesionModel:
    from wbbs_lguq.integrations.segformer_wbbs import (
        get_segformer_model_spec,
        load_wbbs_segformer_model,
    )

    repository_text = str(SEGFORMER_REPOSITORY_ROOT)
    if repository_text not in sys.path:
        sys.path.insert(0, repository_text)
    from src.configs import ConfigHandler
    from src.datasets import load_paired_image_tensor

    spec = get_segformer_model_spec(model_name)
    model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPOSITORY_ROOT, device=device)
    model.eval()
    adapter = adapter_factory(model, spec.task_mode)

    experiment_config = ConfigHandler.from_json(spec.config_path)
    image_size = tuple(experiment_config.data.image_size)
    normalize_mean = experiment_config.data.normalize_mean
    normalize_std = experiment_config.data.normalize_std

    def prepare(anterior_path: Path, posterior_path: Path) -> Tensor:
        image = load_paired_image_tensor(anterior_path, posterior_path, image_size, normalize_mean, normalize_std)
        return image.unsqueeze(0).to(device)

    return ResolvedLesionModel(backend="segformer", model=model, adapter=adapter, prepare=prepare)


def resolve_bone_model(
    backend: Backend,
    model_name: str,
    view: View,
    bone_label: int,
    device: torch.device,
) -> ResolvedLesionModel:
    """Load one model and its bone adapter for either backend by name.

    Same contract as :func:`resolve_lesion_model`, so a script can switch tasks by swapping the
    call. ``bone_label`` is 1 through 12 under the palette in
    ``context/nnunetv2/bone-region-palette.md``; that mapping was verified on 2026-08-12 to be
    identical on both backends over all 2,925 cases and both views, so the same ``bone_label``
    means the same anatomical region regardless of ``backend``.

    The adapter keeps all 13 bone classes of the selected view, so connected components can be
    scored per class; ``bone_label`` only names the current positive class.

    Raises ``ValueError`` for the four registered models with no bone head: nnU-Net's
    ``nnunet_single`` and ``nnunetcbam_single``, and SegFormer's ``segformer_single``.
    """

    _require_bone_capable(backend, model_name)

    if backend == "nnunet":
        from wbbs_lguq.integrations.nnunet_wbbs import WBBSBoneAdapter

        return _resolve_nnunet(
            model_name,
            lambda model: WBBSBoneAdapter(model, view=view, bone_label=bone_label),
            device,
        )
    if backend == "segformer":
        from wbbs_lguq.integrations.segformer_wbbs import WBBSSegFormerBoneAdapter

        return _resolve_segformer(
            model_name,
            lambda model, task_mode: WBBSSegFormerBoneAdapter(
                model, task_mode=task_mode, view=view, bone_label=bone_label
            ),
            device,
        )
    raise ValueError(f"Unknown backend {backend!r}. Expected 'nnunet' or 'segformer'.")
