"""Post-hoc local gradient UQ/pixel-wise gradient UQ support for the WBBS SegFormer models in ``repositories/segformer_multitask``.

The external training project remains the owner of architecture code and model
weights. This module loads its saved run config and checkpoint lazily, adapts
its paired-view lesion output to BCHW logits, and reuses ``WBBSUQRunner`` from
``nnunet_wbbs`` (the runner only depends on the adapter interface, not on
nnU-Net specifically).

Unlike the nnU-Net models, which stack anterior/posterior as two input
channels and split lesion logits by channel, this project's SegFormer models
take one image tensor per forward pass and concatenate paired views along
image *width* (see ``repositories/segformer_multitask/src/datasets.py``,
``load_paired_image_tensor``). View selection here therefore slices logits by
width, not by channel.

All three runs are trained: ``segformer_single``, ``segformer_multihead``,
and ``segformer_multidecoder`` (registry names as of the 2026-08-25 renaming) have real checkpoints
under ``weights/{single_task,dual_head,dual_decoder}/``, verified
through this exact loading path in ``tests/test_segformer_wbbs.py``.

Every run uses an ImageNet-pretrained ``HuggingFacePretrainedMiT`` backbone
(364/364 tensors from ``nvidia/mit-b2``, no missing or mismatched tensors), so
``repositories/segformer_multitask/src`` must carry that backbone class and the
``build_model_from_config`` routing that selects it, or the checkpoint state
dict will not match the constructed model.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Literal, Optional, Union

import torch
from torch import Tensor, nn

from wbbs_lguq.models.adapters import AdapterResolutionError, SegFormerAdapter
from wbbs_lguq.paths import SEGFORMER_REPO, WEIGHTS


LesionTarget = Literal["any", "benign", "malignant"]
View = Literal["anterior", "posterior"]
TaskMode = Literal["single_task", "dual_head", "dual_decoder", "dual_fuse"]

# Background plus the twelve bone regions of context/nnunetv2/bone-region-palette.md. Verified
# 2026-08-12 to be the identical integer-to-region mapping on both backends; see
# context/segformer/bone-label-semantics-verification.md.
BONE_CLASS_COUNT = 13

# Task modes that carry a bone head. single_task has no task_b output at all.
BONE_CAPABLE_TASK_MODES = frozenset({"dual_head", "dual_decoder", "dual_fuse"})

# Sourced from wbbs_lguq.paths instead of a hardcoded literal after 2026-08-25's output/ restructure -
# see that module's docstring and context/experiments/directory-io-governance.md. This file's own
# hardcoded copy of the weights path was exactly the kind of drift that restructure was meant to stop:
# it silently pointed at the old output/weights/ location until fixed here.
DEFAULT_SEGFORMER_REPOSITORY_ROOT = SEGFORMER_REPO
DEFAULT_SEGFORMER_WEIGHTS_ROOT = WEIGHTS


@dataclass(frozen=True)
class SegFormerModelSpec:
    """Location and task mode of one WBBS SegFormer run.

    ``output_dir`` and ``run_name`` must match the training config's
    ``logging.output_dir``/``logging.run_name``; that config writes its own
    snapshot and checkpoints there (``repositories/segformer_multitask/src/logs.py``).
    """

    name: str
    task_mode: TaskMode
    output_dir: Path
    run_name: str

    @property
    def config_path(self) -> Path:
        return self.output_dir / f"{self.run_name}_config.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.output_dir / "checkpoints" / "best.pt"


def default_segformer_model_specs(
    weights_root: Union[Path, str] = DEFAULT_SEGFORMER_WEIGHTS_ROOT,
) -> tuple[SegFormerModelSpec, ...]:
    """Return the three registered WBBS SegFormer runs.

    Matches the run_name/output_dir already set in
    ``repositories/segformer_multitask/configs/folder_single_task.json``,
    ``folder_dual_head.json``, and ``folder_dual_decoder.json``. All three are
    trained and their weights are present, giving the SegFormer counterpart of
    the nnU-Net single-task / multi-task-head / multi-task-decoder ablation.
    """

    root = Path(weights_root)
    return (
        SegFormerModelSpec(
            name="segformer_single",
            task_mode="single_task",
            output_dir=root / "single_task",
            run_name="single_task",
        ),
        SegFormerModelSpec(
            name="segformer_multihead",
            task_mode="dual_head",
            output_dir=root / "dual_head",
            run_name="dual_head",
        ),
        # Alias for the same checkpoint, matching the late/early/mid fission-point naming requested
        # 2026-08-29. segformer_multihead stays too, same reasoning as nnunet_wbbs.py's nnunet_late.
        SegFormerModelSpec(
            name="segformer_late",
            task_mode="dual_head",
            output_dir=root / "dual_head",
            run_name="dual_head",
        ),
        SegFormerModelSpec(
            name="segformer_multidecoder",
            task_mode="dual_decoder",
            output_dir=root / "dual_decoder",
            run_name="dual_decoder",
        ),
        # Alias for the same checkpoint, matching the late/early/mid fission-point naming.
        SegFormerModelSpec(
            name="segformer_early",
            task_mode="dual_decoder",
            output_dir=root / "dual_decoder",
            run_name="dual_decoder",
        ),
        # Middle Fission (intent.md's Resolved 2026-08-26 entry): splits the fusion conv per task
        # while keeping per-scale projections shared. No older name to alias - task_mode="dual_fuse"
        # never existed before this checkpoint. Registry name is segformer_mid (short suffix,
        # matching nnU-Net's own _mid convention) even though the prose fission-point name is
        # "Middle" - see intent.md's "Fixed facts" section.
        SegFormerModelSpec(
            name="segformer_mid",
            task_mode="dual_fuse",
            output_dir=root / "dual_fuse",
            run_name="dual_fuse",
        ),
    )


def get_segformer_model_spec(
    name: str,
    weights_root: Union[Path, str] = DEFAULT_SEGFORMER_WEIGHTS_ROOT,
) -> SegFormerModelSpec:
    """Resolve one of the three model names from :func:`default_segformer_model_specs`."""

    specs = {spec.name: spec for spec in default_segformer_model_specs(weights_root)}
    try:
        return specs[name]
    except KeyError as error:
        raise KeyError(f"Unknown WBBS SegFormer model '{name}'. Available: {list(specs)}") from error


def load_wbbs_segformer_model(
    spec: SegFormerModelSpec,
    repository_root: Union[str, Path] = DEFAULT_SEGFORMER_REPOSITORY_ROOT,
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """Build and restore one registered SegFormer model with gradients available.

    The external repository's dependencies must be installed. This function
    does not call ``torch.no_grad``; callers can use the result directly with
    ``WBBSUQRunner`` from :mod:`wbbs_lguq.integrations.nnunet_wbbs`.
    """

    repository = Path(repository_root)
    if not repository.is_dir():
        raise FileNotFoundError(f"SegFormer repository is unavailable: {repository}")
    if not spec.config_path.is_file():
        raise FileNotFoundError(f"Required {spec.name} config is unavailable: {spec.config_path}")
    if not spec.checkpoint_path.is_file():
        raise FileNotFoundError(f"Required {spec.name} checkpoint is unavailable: {spec.checkpoint_path}")

    repository_text = str(repository)
    if repository_text not in sys.path:
        sys.path.insert(0, repository_text)
    from src.configs import ConfigHandler
    from src.train import build_model_from_config

    experiment_config = ConfigHandler.from_json(spec.config_path)
    if experiment_config.model.task_mode != spec.task_mode:
        raise ValueError(
            f"{spec.name}: config task_mode={experiment_config.model.task_mode!r} "
            f"does not match spec.task_mode={spec.task_mode!r}."
        )
    model = build_model_from_config(experiment_config.model)
    device_value = torch.device(device)
    model = model.to(device_value)
    try:
        checkpoint = torch.load(spec.checkpoint_path, map_location=device_value, weights_only=False)
    except TypeError:  # pragma: no cover - compatibility with older PyTorch
        checkpoint = torch.load(spec.checkpoint_path, map_location=device_value)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _task_scoped_target_modules(
    adapter: SegFormerAdapter,
    task_mode: TaskMode,
    task: Literal["a", "b"],
) -> "OrderedDict[str, nn.Module]":
    """Return only the modules the selected task's logits actually flow through.

    The base :class:`SegFormerAdapter` lists every decoder and head it can find, which is right for
    generic inspection and wrong for gradient-based UQ: differentiating a bone logit with respect to
    ``decoder_a`` in a dual-decoder model raises "differentiated Tensor ... not used in the graph",
    because the bone output never passes through the lesion decoder. Both nnU-Net adapters already
    scope to one task (``nnunet_wbbs.WBBSLesionAdapter``/``WBBSBoneAdapter`` resolve
    ``decoders['lesion']`` or ``decoders['bone']``), so this keeps the two backends consistent.

    dual_head shares one decoder between the tasks, so both tasks legitimately see it; only the
    heads are task-specific there.
    """

    model = adapter.model
    modules: "OrderedDict[str, nn.Module]" = OrderedDict()

    if task_mode == "dual_fuse":
        # DualFuseSegFormer (Middle Fission): a shared `trunk` (SegFormerProjectionTrunk, per-scale
        # projections only) feeding two independent `fuse_a`/`fuse_b` (SegFormerFusionHead, each
        # wrapping its own `.fuse` conv+BN+ReLU). The shared trunk is deliberately not exposed here,
        # same reasoning as nnunet_wbbs.py's `tails` branch: it is identical for every task, so it
        # cannot isolate lesion-specific attribution.
        fuse_name = f"fuse_{task}"
        fuse_head = getattr(model, fuse_name, None)
        fuse = getattr(fuse_head, "fuse", None)
        if isinstance(fuse, nn.Module):
            modules[f"{fuse_name}.fuse"] = fuse
        head_name = f"head_{task}"
        head = getattr(model, head_name, None)
        classifier = getattr(head, "classifier", None)
        if isinstance(classifier, nn.Module):
            modules[f"{head_name}.classifier"] = classifier
        if not modules:
            raise AdapterResolutionError(
                f"No task-{task} fuse or head resolved for task_mode='dual_fuse'. "
                f"Expected '{fuse_name}.fuse' and/or '{head_name}.classifier' on the model."
            )
        return modules

    if task_mode == "dual_decoder":
        decoder_name = "decoder_a" if task == "a" else "decoder_b"
    else:
        decoder_name = "decoder"
    decoder = getattr(model, decoder_name, None)
    if decoder is not None:
        modules.update(adapter._project_fuse_modules(decoder_name, decoder))

    head_name = "head" if task_mode == "single_task" else f"head_{task}"
    head = getattr(model, head_name, None)
    classifier = getattr(head, "classifier", None)
    if isinstance(classifier, nn.Module):
        modules[f"{head_name}.classifier"] = classifier

    if not modules:
        raise AdapterResolutionError(
            f"No task-{task} decoder or head resolved for task_mode={task_mode!r}. "
            f"Expected '{decoder_name}' and/or '{head_name}' on the model."
        )
    return modules


class WBBSSegFormerLesionAdapter(SegFormerAdapter):
    """Expose one paired-view lesion target from a WBBS SegFormer model.

    ``target_modules`` is scoped to the modules the lesion (task_a) logits flow through: the shared
    ``decoder`` for single-task and dual-head, ``decoder_a`` for dual-decoder, plus the matching
    head. The bone-only ``decoder_b``/``head_b`` are deliberately excluded, since gradients of a
    lesion logit with respect to them do not exist.
    """

    def __init__(
        self,
        model: nn.Module,
        task_mode: TaskMode,
        view: View,
        lesion_target: LesionTarget = "malignant",
    ) -> None:
        super().__init__(model)
        if task_mode not in {"single_task", "dual_head", "dual_decoder", "dual_fuse"}:
            raise ValueError("task_mode must be one of: single_task, dual_head, dual_decoder, dual_fuse.")
        if view not in {"anterior", "posterior"}:
            raise ValueError("view must be 'anterior' or 'posterior'.")
        if lesion_target not in {"any", "benign", "malignant"}:
            raise ValueError("lesion_target must be one of: any, benign, malignant.")
        self.task_mode = task_mode
        self.view = view
        self.lesion_target = lesion_target

    @property
    def positive_class_index(self) -> int:
        return 1 if self.lesion_target in {"any", "benign"} else 2

    def target_modules(self) -> dict[str, nn.Module]:
        return _task_scoped_target_modules(self, self.task_mode, "a")

    def _lesion_logits(self, image: Tensor) -> Tensor:
        output = self.model(image)
        if not isinstance(output, Mapping):
            raise TypeError("WBBS SegFormer output must be a mapping of named logits.")
        key = "logits" if self.task_mode == "single_task" else "task_a_logits"
        logits = output.get(key)
        if not isinstance(logits, Tensor):
            raise TypeError(f"WBBS SegFormer output must contain BCHW logits under '{key}'.")
        if logits.ndim != 4 or logits.shape[1] != 3:
            raise ValueError(f"Expected 3-class lesion logits [B, 3, H, W], got {tuple(logits.shape)}.")
        width = logits.shape[-1]
        if width % 2 != 0:
            raise ValueError(
                f"Paired lesion logits width must be even to split anterior/posterior, got {width}."
            )
        half = width // 2
        return logits[..., :half] if self.view == "anterior" else logits[..., half:]

    def forward(self, image: Tensor) -> Tensor:
        logits = self._lesion_logits(image)
        if self.lesion_target != "any":
            return logits
        # logsumexp preserves the original softmax probability of benign OR
        # malignant lesion while providing a binary foreground/background task.
        foreground = torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)
        return torch.cat((logits[:, 0:1], foreground), dim=1)


def _split_paired_view(logits: Tensor, view: View) -> Tensor:
    """Select one view from logits whose two views are concatenated along image width.

    This is the SegFormer counterpart of the nnU-Net adapters' channel slicing. The paired canvas
    is ``[anterior | posterior]`` along width (``repositories/segformer_multitask/src/datasets.py``,
    ``load_paired_image_tensor``), so a view is a width slice and every class channel is kept.
    """

    width = logits.shape[-1]
    if width % 2 != 0:
        raise ValueError(f"Paired logits width must be even to split anterior/posterior, got {width}.")
    half = width // 2
    return logits[..., :half] if view == "anterior" else logits[..., half:]


class WBBSSegFormerBoneAdapter(SegFormerAdapter):
    """Expose one paired-view bone label from a bone-capable WBBS SegFormer model.

    Mirrors :class:`wbbs_lguq.integrations.nnunet_wbbs.WBBSBoneAdapter`, with one deliberate
    difference: the nnU-Net adapter selects a view by slicing channels ``0:13`` or ``13:26`` of a
    26-channel output, while this project's SegFormer models emit a single 13-channel ``task_b``
    output over a canvas holding both views side by side, so the view is a *width* slice instead.

    All 13 classes of the selected view are preserved, never reduced to a binary map, because local
    gradient UQ scores connected components separately per bone class and needs the full class
    posterior to do that. ``positive_class_index`` names which of those classes is the current
    target.

    ``target_modules`` is scoped to the bone (task_b) path: the shared ``decoder`` for dual-head,
    ``decoder_b`` for dual-decoder, plus ``head_b``. The lesion-only modules are excluded because a
    bone logit has no gradient with respect to them.

    ``segformer_single`` has no bone head and is rejected at construction rather than failing later
    with a confusing missing-key error.
    """

    def __init__(
        self,
        model: nn.Module,
        task_mode: TaskMode,
        view: View,
        bone_label: int,
    ) -> None:
        super().__init__(model)
        if task_mode not in BONE_CAPABLE_TASK_MODES:
            raise ValueError(
                f"task_mode={task_mode!r} has no bone head. "
                f"Bone-capable task modes: {sorted(BONE_CAPABLE_TASK_MODES)}."
            )
        if view not in {"anterior", "posterior"}:
            raise ValueError("view must be 'anterior' or 'posterior'.")
        if not isinstance(bone_label, int) or isinstance(bone_label, bool):
            raise ValueError("bone_label must be an integer from 1 through 12.")
        if not 1 <= bone_label < BONE_CLASS_COUNT:
            raise ValueError("bone_label must be an integer from 1 through 12.")
        self.task_mode = task_mode
        self.view = view
        self.bone_label = bone_label

    @property
    def positive_class_index(self) -> int:
        return self.bone_label

    def target_modules(self) -> dict[str, nn.Module]:
        return _task_scoped_target_modules(self, self.task_mode, "b")

    def forward(self, image: Tensor) -> Tensor:
        output = self.model(image)
        if not isinstance(output, Mapping):
            raise TypeError("WBBS SegFormer output must be a mapping of named logits.")
        logits = output.get("task_b_logits")
        if not isinstance(logits, Tensor):
            raise TypeError("WBBS SegFormer output must contain BCHW bone logits under 'task_b_logits'.")
        if logits.ndim != 4 or logits.shape[1] != BONE_CLASS_COUNT:
            raise ValueError(
                f"Expected {BONE_CLASS_COUNT}-class bone logits [B, {BONE_CLASS_COUNT}, H, W], "
                f"got {tuple(logits.shape)}."
            )
        return _split_paired_view(logits, self.view)
