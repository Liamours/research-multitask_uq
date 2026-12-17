"""Post-hoc local gradient UQ/pixel-wise gradient UQ support for the six trained BS-80K nnU-Net models.

The external training project remains the owner of architecture code and model
weights. This module loads its plans/checkpoints lazily, adapts its paired-view
lesion output to BCHW logits, and supplies reusable local gradient UQ/pixel-wise gradient UQ entry points.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Literal, Optional, Union

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from wbbs_lguq.common import RegionScore
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.models.adapters import AdapterResolutionError, BaseSegmentationAdapter
from wbbs_lguq.paths import NNUNET_REPO, NNUNET_RESULTS
from wbbs_lguq.pguq.scorer import AuxiliaryTarget, PixelGradientsUQ, PixelScoreMap


View = Literal["anterior", "posterior"]
LesionTarget = Literal["any", "benign", "malignant"]
ModelTopology = Literal["single_decoder", "dual_head", "dual_decoder", "trunk_tail"]
_BONE_CLASS_COUNT = 13


DEFAULT_NNUNET_RESULTS_ROOT = NNUNET_RESULTS
DEFAULT_NNUNET_REPOSITORY_ROOT = NNUNET_REPO


@dataclass(frozen=True)
class WBBSModelSpec:
    """Location and topology of one trained paired-view WBBS model."""

    name: str
    topology: ModelTopology
    uses_cbam: bool
    dataset_name: str
    trainer_name: str
    results_root: Path = DEFAULT_NNUNET_RESULTS_ROOT
    fold: int = 0
    checkpoint_file: str = "checkpoint_best.pth"

    @property
    def model_dir(self) -> Path:
        return self.results_root / self.dataset_name / self.trainer_name

    @property
    def plans_path(self) -> Path:
        return self.model_dir / "plans.json"

    @property
    def dataset_path(self) -> Path:
        return self.model_dir / "dataset.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.model_dir / f"fold_{self.fold}" / self.checkpoint_file


def default_wbbs_model_specs(
    results_root: Union[Path, str] = DEFAULT_NNUNET_RESULTS_ROOT,
) -> tuple[WBBSModelSpec, ...]:
    """Return the six registered best-checkpoint model specifications.

    ``results_root`` makes the registry portable without changing source code.
    Models are loaded one at a time; they are not an uncertainty ensemble.
    """

    root = Path(results_root)
    return (
        WBBSModelSpec(
            name="nnunet_single",
            topology="single_decoder",
            uses_cbam=False,
            dataset_name="Dataset261_BS80KLesionOnly",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansA1Lesion2GB__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # Repointed 2026-09-04 to the post_norm-fixed checkpoint (verified via the 3-signal
            # check: training curve, nnU-Net's own internal validation, per-view/class test-split
            # scan - both views healthy). The un-suffixed plan this used to point at
            # (nnUNetPlansA1ControlledBatch4CBAM, no "PostNorm") is the original, pre-fix run that
            # collapsed to 0 malignant/benign pixels; this registry entry was never repointed after
            # the fix was found and verified, so every downstream artifact under this name
            # (metrics/, inferences/, external_classification, UQ scoring) predates the fix and is
            # stale - all being regenerated against the checkpoint below.
            name="nnunetcbam_single",
            topology="single_decoder",
            uses_cbam=True,
            dataset_name="Dataset261_BS80KLesionOnly",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansA1ControlledBatch4CBAMPostNorm__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            name="nnunet_multihead",
            topology="dual_head",
            uses_cbam=False,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansMultiTask2GB__2d",
            results_root=root,
        ),
        # Alias for the same checkpoint, matching the late/early/earlymid/mid fission-point naming
        # requested 2026-08-29 for new pipeline work. `nnunet_multihead` stays too: 56 existing
        # scripts (manuscript figures/analyses) already resolve by that name and were not touched.
        WBBSModelSpec(
            name="nnunet_late",
            topology="dual_head",
            uses_cbam=False,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansMultiTask2GB__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # Repointed 2026-09-04: nnUNetPlansA2ControlledBatch4CBAM never had a checkpoint trained
            # under it at all (confirmed: no such folder ever existed under
            # weights/nnunet/Dataset260_BS80KLesionBoneMT/). The real Late Fission CBAM attempts this
            # session both used nnUNetPlansMultiTaskCBAMPostNorm: a from-scratch run collapsed to 0
            # lesion pixels for all 100 epochs (root-caused via 3 instrumented diagnostic runs to a
            # fast, smooth, structural slide into predicting background everywhere - not a broken
            # run, just a very strong local optimum under this project's severe lesion/background
            # imbalance); warm-starting the shared encoder/decoder/lesion head from the already-
            # working single-task CBAM post_norm checkpoint instead of random init (see
            # nnUNetTrainerMultiTaskCBAMWarmStart_100epochs.py) skipped that collapse entirely and
            # verified healthy on all 3 signals: training curve, internal validation (both views,
            # substantial pixel counts), and this test-split evaluation (Dice 0.49-0.59 across all 4
            # view/class cells). That is the checkpoint this entry now names.
            name="nnunetcbam_multihead",
            topology="dual_head",
            uses_cbam=True,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTaskCBAMWarmStart_100epochs__nnUNetPlansMultiTaskCBAMPostNorm__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            name="nnunet_multidecoder",
            topology="dual_decoder",
            uses_cbam=False,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansA3ControlledBatch4__2d",
            results_root=root,
        ),
        # Alias for the same checkpoint, matching the late/early/earlymid/mid fission-point naming.
        # nnunet_multidecoder stays too: existing scripts already resolve by that name.
        WBBSModelSpec(
            name="nnunet_early",
            topology="dual_decoder",
            uses_cbam=False,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansA3ControlledBatch4__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # Collapsed during its original training (near-zero predicted malignant regions); kept
            # under this technical name, not renamed to the clean nnunetcbam_multidecoder scheme,
            # because registry.py's nnunetcbam_multidecoder entry names the *retrained* checkpoint
            # (scripts/_retrained_a3_cbam.py resolves it without editing this frozen file). This
            # entry stays reachable under its own name for the before/after retraining comparison.
            name="a3_dual_decoder_cbam",
            topology="dual_decoder",
            uses_cbam=True,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansA3ControlledBatch4CBAM__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # Added 2026-09-05/10: registry.py's ModelEntry for this name existed with no matching
            # spec here at all - scripts/_retrained_a3_cbam.py's monkeypatch was meant to supply one
            # but points at a path from a deleted pre-reset child project that no longer exists, so
            # this name was unloadable. Fixed by training a real checkpoint: from-scratch CBAM
            # multitask training collapses (same class-imbalance mechanism root-caused for Late
            # Fission, see the plan's CBAM root-cause section), so this used the same warm-start fix -
            # shared encoder/decoders.lesion/heads.lesion loaded from the working single-task CBAM
            # post_norm checkpoint (nnUNetTrainerMultiTaskDualDecoderCBAMWarmStart_100epochs.py),
            # decoders.bone/heads.bone left at random init. Verified on all 3 signals: training curve
            # stable (benign ~0.51-0.60, malignant ~0.42-0.49 through the last 10 epochs), internal
            # validation both views substantial (anterior 150/292 cases with malignant pixels,
            # posterior 132/292), test-split Dice 0.49-0.59 across all 4 view/class cells.
            name="nnunetcbam_multidecoder",
            topology="dual_decoder",
            uses_cbam=True,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTaskDualDecoderCBAMWarmStart_100epochs__nnUNetPlansMultiTaskDualDecoderCBAMPostNorm__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # MultiTaskEarlyMidUNet: shared `trunk` (1 decoder stage) + per-task `tails` (6 stages
            # each) + per-task `heads` - a third topology shape, neither dual_head's single shared
            # `decoder` nor dual_decoder's full per-task `decoders`. See
            # _decoder_and_prefix()'s `tails` branch above.
            name="nnunet_earlymid",
            topology="trunk_tail",
            uses_cbam=False,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansMultiTaskEarlyMid__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # Added 2026-09-10, new entry (no pre-reset legacy name to alias, unlike
            # nnunetcbam_multihead/nnunetcbam_multidecoder). From-scratch training would be expected
            # to collapse the same way Late/Early Fission CBAM both did (severe lesion/background
            # class imbalance, see the plan's CBAM root-cause section), so this used the same
            # warm-start fix from the start: shared encoder/trunk/tails.lesion/heads.lesion loaded
            # from the working single-task CBAM post_norm checkpoint
            # (nnUNetTrainerMultiTaskTrunkTailCBAMWarmStart_100epochs.py, trunk_stages=1 for this
            # fission point), tails.bone/heads.bone left at random init. Verified on all 3 signals:
            # training curve stable (benign ~0.51-0.58, malignant ~0.39-0.45 through the last 10
            # epochs), internal validation both views substantial (anterior 147/292 cases with
            # malignant pixels, posterior 129/292), test-split Dice 0.47-0.59 across all 4 view/class
            # cells.
            name="nnunetcbam_earlymid",
            topology="trunk_tail",
            uses_cbam=True,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTaskEarlyMidCBAMWarmStart_100epochs__nnUNetPlansMultiTaskEarlyMidCBAMPostNorm__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # MultiTaskMidUNet: same trunk/tails shape as EarlyMid, but the trunk covers 6 of 7
            # stages, so the per-task tail is only 1 stage (index 0 only, not 0-5).
            name="nnunet_mid",
            topology="trunk_tail",
            uses_cbam=False,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTask_100epochs__nnUNetPlansMultiTaskMid__2d",
            results_root=root,
        ),
        WBBSModelSpec(
            # Added 2026-09-10, same treatment as nnunetcbam_earlymid: new entry (no pre-reset legacy
            # name to alias), trained from the start with the warm-start fix
            # (nnUNetTrainerMultiTaskTrunkTailCBAMWarmStart_100epochs.py, trunk_stages=6 for this
            # fission point - Mid's tail is only 1 stage, so far fewer bone-specific tail parameters
            # stay at random init than Early-Mid's 6-stage tail). Verified on all 3 signals: training
            # curve stable (benign ~0.49-0.57, malignant ~0.44-0.49 through the last 10 epochs),
            # internal validation both views substantial (anterior 132/292 cases with malignant
            # pixels, posterior 124/292), test-split Dice 0.46-0.59 across all 4 view/class cells.
            name="nnunetcbam_mid",
            topology="trunk_tail",
            uses_cbam=True,
            dataset_name="Dataset260_BS80KLesionBoneMT",
            trainer_name="nnUNetTrainerMultiTaskMidCBAMWarmStart_100epochs__nnUNetPlansMultiTaskMidCBAMPostNorm__2d",
            results_root=root,
        ),
    )


def get_wbbs_model_spec(
    name: str,
    results_root: Union[Path, str] = DEFAULT_NNUNET_RESULTS_ROOT,
) -> WBBSModelSpec:
    """Resolve one of the six model names from :func:`default_wbbs_model_specs`."""

    specs = {spec.name: spec for spec in default_wbbs_model_specs(results_root)}
    try:
        return specs[name]
    except KeyError as error:
        raise KeyError(f"Unknown WBBS model '{name}'. Available: {list(specs)}") from error


@dataclass(frozen=True)
class WBBSPreparedCase:
    """Normalized and right/bottom-padded paired WBBS input."""

    image: Tensor
    original_hw: tuple[int, int]
    padding_hw: tuple[int, int]

    def to(self, device: Union[str, torch.device]) -> "WBBSPreparedCase":
        return WBBSPreparedCase(
            image=self.image.to(device),
            original_hw=self.original_hw,
            padding_hw=self.padding_hw,
        )


def _as_grayscale_tensor(image: Tensor) -> Tensor:
    tensor = torch.as_tensor(image, dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError(f"Expected one grayscale image [H, W], got {tuple(tensor.shape)}.")
    return tensor


def _zscore(image: Tensor) -> Tensor:
    mean = image.mean()
    std = image.std(unbiased=False)
    if float(std.item()) < 1e-8:
        return image - mean
    return (image - mean) / std


def prepare_wbbs_pair(
    anterior: Tensor,
    posterior: Tensor,
    stride_multiple: tuple[int, int] = (128, 64),
) -> WBBSPreparedCase:
    """Create the A1/A2/A3 input tensor from two grayscale views.

    Inputs are independently z-score normalized, arranged as anterior/posterior
    channels, then right/bottom padded. Resizing is intentionally not implicit;
    callers must make the baseline and UQ resize policy match.
    """

    anterior_tensor = _as_grayscale_tensor(anterior)
    posterior_tensor = _as_grayscale_tensor(posterior)
    if tuple(anterior_tensor.shape) != tuple(posterior_tensor.shape):
        raise ValueError(
            "Anterior and posterior image shapes must match; got "
            f"{tuple(anterior_tensor.shape)} and {tuple(posterior_tensor.shape)}."
        )
    multiple_h, multiple_w = stride_multiple
    if multiple_h <= 0 or multiple_w <= 0:
        raise ValueError("stride_multiple values must be positive.")
    height, width = (int(value) for value in anterior_tensor.shape)
    image = torch.stack((_zscore(anterior_tensor), _zscore(posterior_tensor)), dim=0).unsqueeze(0)
    pad_h = (multiple_h - height % multiple_h) % multiple_h
    pad_w = (multiple_w - width % multiple_w) % multiple_w
    if pad_h or pad_w:
        image = functional.pad(image, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    return WBBSPreparedCase(image=image, original_hw=(height, width), padding_hw=(pad_h, pad_w))


def prepare_wbbs_png_pair(
    anterior_path: Union[str, Path],
    posterior_path: Union[str, Path],
    stride_multiple: tuple[int, int] = (128, 64),
    resize_to_hw: Optional[tuple[int, int]] = None,
) -> WBBSPreparedCase:
    """Read two PNG views and delegate to :func:`prepare_wbbs_pair`.

    Pillow is imported only when PNG input is requested, so the core adapter
    remains usable in an inference environment that supplies tensors directly.
    """

    try:
        import numpy as np
        from PIL import Image
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("PNG preprocessing requires numpy and Pillow.") from error

    def read(path: Union[str, Path]) -> Tensor:
        with Image.open(path) as image:
            grayscale = image.convert("L")
            if resize_to_hw is not None:
                height, width = resize_to_hw
                grayscale = grayscale.resize((width, height), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(grayscale, dtype=np.float32).copy())

    return prepare_wbbs_pair(read(anterior_path), read(posterior_path), stride_multiple)


def stride_multiple_from_plans(plans_path: Union[str, Path]) -> tuple[int, int]:
    """Read the 2D downsampling multiple from an nnU-Net plans file."""

    with Path(plans_path).open(encoding="utf-8") as handle:
        plans = json.load(handle)
    try:
        strides = plans["configurations"]["2d"]["architecture"]["arch_kwargs"]["strides"]
    except KeyError as error:
        raise ValueError(f"Invalid nnU-Net plans file: missing {error.args[0]}.") from error
    multiple_h, multiple_w = 1, 1
    for stride in strides:
        if len(stride) != 2:
            raise ValueError(f"Expected 2D stride, got {stride!r}.")
        multiple_h *= int(stride[0])
        multiple_w *= int(stride[1])
    return multiple_h, multiple_w


def _mapping_module(value: object, key: str) -> Optional[nn.Module]:
    if isinstance(value, Mapping):
        module = value.get(key)
        return module if isinstance(module, nn.Module) else None
    try:
        module = value[key]  # type: ignore[index]
    except (KeyError, TypeError, AttributeError):
        return None
    return module if isinstance(module, nn.Module) else None


def _module_sequence(value: object) -> list[nn.Module]:
    if isinstance(value, (nn.ModuleList, nn.Sequential, list, tuple)):
        modules = list(value)
    else:
        return []
    return modules if all(isinstance(module, nn.Module) for module in modules) else []


class WBBSLesionAdapter(BaseSegmentationAdapter):
    """Expose one paired-view lesion target from A1, A2, or A3 nnU-Net outputs."""

    def __init__(
        self,
        model: nn.Module,
        view: View,
        lesion_target: LesionTarget = "malignant",
        crop_hw: Optional[tuple[int, int]] = None,
    ) -> None:
        super().__init__(model)
        if view not in {"anterior", "posterior"}:
            raise ValueError("view must be 'anterior' or 'posterior'.")
        if lesion_target not in {"any", "benign", "malignant"}:
            raise ValueError("lesion_target must be one of: any, benign, malignant.")
        self.view = view
        self.lesion_target = lesion_target
        self.crop_hw = crop_hw

    @property
    def positive_class_index(self) -> int:
        return 1 if self.lesion_target in {"any", "benign"} else 2

    def _lesion_logits(self, image: Tensor) -> Tensor:
        output = self.model(image)
        logits = output if isinstance(output, Tensor) else None
        if logits is None and isinstance(output, Mapping):
            candidate = output.get("lesion")
            logits = candidate if isinstance(candidate, Tensor) else None
        if not isinstance(logits, Tensor):
            raise TypeError("WBBS nnU-Net output must contain BCHW logits under the 'lesion' key.")
        if logits.ndim != 4 or logits.shape[1] != 6:
            raise ValueError(f"Expected paired lesion logits [B, 6, H, W], got {tuple(logits.shape)}.")
        start = 0 if self.view == "anterior" else 3
        selected = logits[:, start : start + 3]
        if self.crop_hw is not None:
            height, width = self.crop_hw
            if height <= 0 or width <= 0 or height > selected.shape[-2] or width > selected.shape[-1]:
                raise ValueError(
                    f"crop_hw={self.crop_hw} is invalid for lesion logits {tuple(selected.shape[-2:])}."
                )
            selected = selected[..., :height, :width]
        return selected

    def forward(self, image: Tensor) -> Tensor:
        logits = self._lesion_logits(image)
        if self.lesion_target != "any":
            return logits
        # logsumexp preserves the original softmax probability of benign OR
        # malignant lesion while providing a binary foreground/background task.
        foreground = torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)
        return torch.cat((logits[:, 0:1], foreground), dim=1)

    def _decoder_and_prefix(self) -> tuple[nn.Module, str]:
        lesion_decoder = _mapping_module(getattr(self.model, "decoders", None), "lesion")
        if lesion_decoder is not None:
            return lesion_decoder, "lesion_decoder"
        # Early-Mid/Mid Fission (_PartialSharedDecoderMultiTaskUNet): a shared `trunk` plus a
        # per-task `tails` dict, not a full per-task `decoders` dict. The tail is the task-specific
        # part, so it plays the same role `decoders['lesion']` plays for dual_decoder - same prefix,
        # so existing "lesion_decoder.block_N" GRADIENT_TARGETS conventions still parse, just with a
        # different (smaller) block count. The shared `trunk` is intentionally not exposed here: it
        # is identical for every task, so it cannot isolate lesion-specific attribution.
        lesion_tail = _mapping_module(getattr(self.model, "tails", None), "lesion")
        if lesion_tail is not None:
            return lesion_tail, "lesion_decoder"
        decoder = getattr(self.model, "decoder", None)
        if isinstance(decoder, nn.Module):
            return decoder, "decoder"
        raise AdapterResolutionError(
            "WBBS model exposes neither `decoder`, `decoders['lesion']`, nor `tails['lesion']`."
        )

    def target_modules(self) -> dict[str, nn.Module]:
        decoder, prefix = self._decoder_and_prefix()
        blocks = _module_sequence(getattr(decoder, "stages", None))
        if not blocks:
            raise AdapterResolutionError("WBBS decoder does not expose ordered `stages`.")
        modules: "OrderedDict[str, nn.Module]" = OrderedDict(
            (f"{prefix}.block_{index}", block) for index, block in enumerate(blocks)
        )
        for index, block in enumerate(_module_sequence(getattr(decoder, "attention_blocks", None))):
            if any(parameter.requires_grad for parameter in block.parameters()):
                modules[f"{prefix}.cbam_{index}"] = block
        lesion_head = _mapping_module(getattr(self.model, "heads", None), "lesion")
        if lesion_head is not None:
            modules["lesion_head"] = lesion_head
        return modules

    def target_names(self) -> list[str]:
        return list(self.target_modules().keys())

    def target_parameters(self, target_name: str) -> list[nn.Parameter]:
        self.validate_target(target_name)
        parameters = [
            parameter
            for parameter in self.target_modules()[target_name].parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise AdapterResolutionError(f"Target '{target_name}' has no trainable parameters.")
        return parameters


class WBBSBoneAdapter(BaseSegmentationAdapter):
    """Expose one paired-view bone label from a bone-capable WBBS model.

    Local gradient UQ must score connected components separately for each predicted bone
    class. This adapter therefore always preserves the selected view's full
    13-class bone logits while exposing one foreground class index.
    """

    def __init__(
        self,
        model: nn.Module,
        view: View,
        bone_label: int,
        crop_hw: Optional[tuple[int, int]] = None,
    ) -> None:
        super().__init__(model)
        if view not in {"anterior", "posterior"}:
            raise ValueError("view must be 'anterior' or 'posterior'.")
        if not 1 <= bone_label < _BONE_CLASS_COUNT:
            raise ValueError("bone_label must be an integer from 1 through 12.")
        self.view = view
        self.bone_label = bone_label
        self.crop_hw = crop_hw

    @property
    def positive_class_index(self) -> int:
        return self.bone_label

    def forward(self, image: Tensor) -> Tensor:
        output = self.model(image)
        logits = output if isinstance(output, Tensor) else None
        if logits is None and isinstance(output, Mapping):
            candidate = output.get("bone")
            logits = candidate if isinstance(candidate, Tensor) else None
        if not isinstance(logits, Tensor):
            raise TypeError("WBBS nnU-Net output must contain BCHW logits under the 'bone' key.")
        expected_channels = 2 * _BONE_CLASS_COUNT
        if logits.ndim != 4 or logits.shape[1] != expected_channels:
            raise ValueError(
                f"Expected paired bone logits [B, {expected_channels}, H, W], got {tuple(logits.shape)}."
            )
        start = 0 if self.view == "anterior" else _BONE_CLASS_COUNT
        selected = logits[:, start : start + _BONE_CLASS_COUNT]
        if self.crop_hw is not None:
            height, width = self.crop_hw
            if height <= 0 or width <= 0 or height > selected.shape[-2] or width > selected.shape[-1]:
                raise ValueError(
                    f"crop_hw={self.crop_hw} is invalid for bone logits {tuple(selected.shape[-2:])}."
                )
            selected = selected[..., :height, :width]
        return selected

    def _decoder_and_prefix(self) -> tuple[nn.Module, str]:
        bone_decoder = _mapping_module(getattr(self.model, "decoders", None), "bone")
        if bone_decoder is not None:
            return bone_decoder, "bone_decoder"
        decoder = getattr(self.model, "decoder", None)
        if isinstance(decoder, nn.Module):
            return decoder, "decoder"
        raise AdapterResolutionError("WBBS model exposes neither `decoder` nor `decoders['bone']`.")

    def target_modules(self) -> dict[str, nn.Module]:
        decoder, prefix = self._decoder_and_prefix()
        blocks = _module_sequence(getattr(decoder, "stages", None))
        if not blocks:
            raise AdapterResolutionError("WBBS bone decoder does not expose ordered `stages`.")
        modules: "OrderedDict[str, nn.Module]" = OrderedDict(
            (f"{prefix}.block_{index}", block) for index, block in enumerate(blocks)
        )
        for index, block in enumerate(_module_sequence(getattr(decoder, "attention_blocks", None))):
            if any(parameter.requires_grad for parameter in block.parameters()):
                modules[f"{prefix}.cbam_{index}"] = block
        bone_head = _mapping_module(getattr(self.model, "heads", None), "bone")
        if bone_head is not None:
            modules["bone_head"] = bone_head
        return modules

    def target_names(self) -> list[str]:
        return list(self.target_modules().keys())

    def target_parameters(self, target_name: str) -> list[nn.Parameter]:
        self.validate_target(target_name)
        parameters = [
            parameter
            for parameter in self.target_modules()[target_name].parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise AdapterResolutionError(f"Target '{target_name}' has no trainable parameters.")
        return parameters


@dataclass(frozen=True)
class WBBSLesionPrediction:
    """Prediction for the adapter's selected view and lesion target."""

    logits: Tensor
    probabilities: Tensor
    class_map: Tensor
    mask: Tensor


# Prediction fields are task-neutral. Keep the lesion name for API stability
# and expose this alias for callers of the bone branch.
WBBSBonePrediction = WBBSLesionPrediction


class WBBSUQRunner:
    """Run prediction plus local gradient UQ/pixel-wise gradient UQ for one selected WBBS task class."""

    def __init__(self, adapter: BaseSegmentationAdapter) -> None:
        self.adapter = adapter

    @property
    def positive_class_index(self) -> int:
        value = getattr(self.adapter, "positive_class_index", None)
        if not isinstance(value, int):
            raise TypeError("WBBSUQRunner requires an adapter with an integer positive_class_index.")
        return value

    def predict(self, image: Tensor) -> WBBSLesionPrediction:
        with torch.no_grad():
            logits = self.adapter.forward(image)
            probabilities = self.adapter.probabilities(logits)
            class_map = probabilities.argmax(dim=1)[0]
            mask = class_map == self.positive_class_index
        return WBBSLesionPrediction(
            logits=logits.detach(),
            probabilities=probabilities.detach(),
            class_map=class_map.detach(),
            mask=mask.detach(),
        )

    def score_lguq(
        self,
        image: Tensor,
        target_name: str,
        connectivity: int = 8,
    ) -> list[RegionScore]:
        prediction = self.predict(image)
        scorer = LocalGradientsUQ(self.adapter, positive_class_index=self.positive_class_index)
        return scorer.score_regions(image, prediction.mask, target_name, connectivity)

    def score_pguq(
        self,
        image: Tensor,
        target_name: str,
        max_pixels: Optional[int] = None,
        auxiliary_target: AuxiliaryTarget = "predicted",
    ) -> PixelScoreMap:
        prediction = self.predict(image)
        scorer = PixelGradientsUQ(
            self.adapter,
            positive_class_index=self.positive_class_index,
            auxiliary_target=auxiliary_target,
        )
        return scorer.score_pixels(
            image=image,
            prediction_mask=prediction.mask,
            target_name=target_name,
            max_pixels=max_pixels,
            auxiliary_target=auxiliary_target,
        )

    def score_pguq_regions(
        self,
        image: Tensor,
        target_name: str,
        max_pixels: Optional[int] = None,
        auxiliary_target: AuxiliaryTarget = "predicted",
        connectivity: int = 8,
        reduction: str = "mean",
    ) -> list[RegionScore]:
        prediction = self.predict(image)
        pixel_scores = self.score_pguq(image, target_name, max_pixels, auxiliary_target)
        scorer = PixelGradientsUQ(
            self.adapter,
            positive_class_index=self.positive_class_index,
            auxiliary_target=auxiliary_target,
        )
        return scorer.aggregate_regions_from_pixel_scores(
            pixel_scores=pixel_scores,
            prediction_mask=prediction.mask,
            target_name=target_name,
            connectivity=connectivity,
            reduction=reduction,
        )


def _import_from_string(path: str) -> Any:
    module_name, attribute_name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attribute_name)


def _resolve_plan_imports(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_plan_imports(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_plan_imports(item) for item in value]
    if isinstance(value, str) and (value.startswith("torch.") or value.startswith("nnunetv2.")):
        return _import_from_string(value)
    return value


def load_wbbs_nnunet_model(
    spec: WBBSModelSpec,
    repository_root: Union[str, Path] = DEFAULT_NNUNET_REPOSITORY_ROOT,
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """Build and restore one registered nnU-Net model with gradients available.

    The external repository's dependencies must be installed. This function does
    not call ``torch.no_grad`` or inference mode; callers can use it directly
    with :class:`WBBSUQRunner`.
    """

    repository = Path(repository_root)
    if not repository.is_dir():
        raise FileNotFoundError(f"nnU-Net repository is unavailable: {repository}")
    for path in (spec.plans_path, spec.dataset_path, spec.checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required {spec.name} asset is unavailable: {path}")
    repository_text = str(repository)
    if repository_text not in sys.path:
        sys.path.insert(0, repository_text)
    with spec.plans_path.open(encoding="utf-8") as handle:
        plans = json.load(handle)
    try:
        architecture = plans["configurations"]["2d"]["architecture"]
        network_class = _import_from_string(architecture["network_class_name"])
        kwargs = _resolve_plan_imports(architecture["arch_kwargs"])
    except (KeyError, AttributeError, ImportError) as error:
        raise RuntimeError(f"Could not construct {spec.name} from {spec.plans_path}.") from error
    for argument in ("input_channels", "num_classes", "deep_supervision"):
        kwargs.pop(argument, None)
    network = network_class(input_channels=2, num_classes=0, deep_supervision=True, **kwargs)
    if hasattr(network, "set_deep_supervision"):
        network.set_deep_supervision(False)
    device_value = torch.device(device)
    network = network.to(device_value)
    try:
        checkpoint = torch.load(spec.checkpoint_path, map_location=device_value, weights_only=False)
    except TypeError:  # pragma: no cover - compatibility with older PyTorch
        checkpoint = torch.load(spec.checkpoint_path, map_location=device_value)
    state_dict = checkpoint.get("network_weights") if isinstance(checkpoint, Mapping) else checkpoint
    if not isinstance(state_dict, Mapping):
        raise RuntimeError(f"Checkpoint does not contain a model state dictionary: {spec.checkpoint_path}")
    network.load_state_dict(state_dict, strict=True)
    network.eval()
    return network
