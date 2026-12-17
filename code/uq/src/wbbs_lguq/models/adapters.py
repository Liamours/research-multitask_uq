from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from typing import Dict, Iterable, List, Sequence

from torch import Tensor, nn
import torch


class AdapterResolutionError(ValueError):
    """Raised when a target block cannot be resolved."""


class BaseSegmentationAdapter(ABC):
    """Adapter interface for post-hoc uncertainty quantification on segmentation models."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @abstractmethod
    def target_names(self) -> List[str]:
        """Return valid human-readable gradient targets."""

    @abstractmethod
    def target_parameters(self, target_name: str) -> List[nn.Parameter]:
        """Resolve a target name into trainable parameters."""

    def target_modules(self) -> Dict[str, nn.Module]:
        return OrderedDict()

    def forward(self, image: Tensor) -> Tensor:
        output = self.model(image)
        if isinstance(output, Tensor):
            return output
        logits = getattr(output, "logits", None)
        if isinstance(logits, Tensor):
            return logits
        if isinstance(output, Mapping) and isinstance(output.get("logits"), Tensor):
            return output["logits"]
        if isinstance(output, (tuple, list)) and output and isinstance(output[0], Tensor):
            return output[0]
        raise TypeError(
            "Model output must be BCHW logits, expose a Tensor `logits` attribute, "
            "contain a `logits` mapping entry, or return logits as its first tuple item."
        )

    def probabilities(self, logits: Tensor) -> Tensor:
        if logits.ndim != 4:
            raise ValueError(f"Expected BCHW logits, got shape {tuple(logits.shape)}")
        if logits.shape[1] == 1:
            foreground = torch.sigmoid(logits)
            background = 1.0 - foreground
            return torch.cat([background, foreground], dim=1)
        return torch.softmax(logits, dim=1)

    def validate_target(self, target_name: str) -> None:
        if target_name not in self.target_names():
            raise AdapterResolutionError(
                f"Unknown target '{target_name}'. Valid targets: {self.target_names()}"
            )


def _module_sequence(value: object) -> List[nn.Module]:
    """Extract ordered target modules from a common model container."""
    if isinstance(value, (nn.ModuleList, nn.Sequential, list, tuple)):
        modules = list(value)
    elif isinstance(value, nn.Module):
        modules = list(value.children()) or [value]
    else:
        return []
    return modules if all(isinstance(module, nn.Module) for module in modules) else []


def _first_module_sequence(values: Iterable[object]) -> List[nn.Module]:
    for value in values:
        modules = _module_sequence(value)
        if modules:
            return modules
    return []


class UNetAdapter(BaseSegmentationAdapter):
    """Adapter for U-Nets exposing ordered decoder blocks.

    Supported layouts are ``model.decoder_blocks`` and
    ``model.decoder.{blocks, decoder_blocks, stages, layers}``.
    """

    def _decoder_blocks(self) -> List[nn.Module]:
        decoder = getattr(self.model, "decoder", None)
        blocks = _first_module_sequence(
            [
                getattr(self.model, "decoder_blocks", None),
                getattr(decoder, "blocks", None),
                getattr(decoder, "decoder_blocks", None),
                getattr(decoder, "stages", None),
                getattr(decoder, "layers", None),
            ]
        )
        if not blocks:
            raise AdapterResolutionError(
                "Model must expose ordered decoder blocks through `decoder_blocks` "
                "or `decoder.{blocks, decoder_blocks, stages, layers}`."
            )
        return blocks

    def target_modules(self) -> Dict[str, nn.Module]:
        modules: "OrderedDict[str, nn.Module]" = OrderedDict(
            (f"decoder.block_{idx}", block) for idx, block in enumerate(self._decoder_blocks())
        )
        segmentation_head = getattr(self.model, "segmentation_head", None)
        if isinstance(segmentation_head, nn.Module):
            modules["segmentation_head"] = segmentation_head
        return modules

    def target_names(self) -> List[str]:
        return list(self.target_modules().keys())

    def target_parameters(self, target_name: str) -> List[nn.Parameter]:
        self.validate_target(target_name)
        module = self.target_modules()[target_name]
        params = [param for param in module.parameters() if param.requires_grad]
        if not params:
            raise AdapterResolutionError(f"Target '{target_name}' has no trainable parameters.")
        return params


class UNetCBAMAdapter(UNetAdapter):
    """Adapter for CBAM U-Nets, including decoder-attention targets."""

    def target_modules(self) -> Dict[str, nn.Module]:
        modules: "OrderedDict[str, nn.Module]" = OrderedDict(super().target_modules())
        decoder = getattr(self.model, "decoder", None)
        attention_blocks = _first_module_sequence(
            [
                getattr(self.model, "decoder_cbam", None),
                getattr(self.model, "cbam_blocks", None),
                getattr(decoder, "cbam_blocks", None),
                getattr(decoder, "attention_blocks", None),
            ]
        )
        modules.update(
            (f"decoder.cbam_{idx}", block) for idx, block in enumerate(attention_blocks)
        )
        return modules


class SegFormerAdapter(BaseSegmentationAdapter):
    """Adapter for common SegFormer decoder-head implementations.

    It supports lightweight ``fusion_layers`` heads, Hugging Face-style
    ``linear_c``/``linear_fuse``/``classifier`` heads, MMSeg-style
    ``linear_c``/``linear_fuse``/``linear_pred`` heads, and this project's own
    ``repositories/segformer_multitask`` layout: a ``decoder`` exposing per-stage
    ``projections`` and a ``fuse`` block, with a separate single-conv ``head``
    (single-task) or ``head_a``/``head_b`` (dual-head, dual-decoder).
    """

    def _decode_head_modules(self, decode_head: nn.Module) -> Dict[str, nn.Module]:
        modules: "OrderedDict[str, nn.Module]" = OrderedDict()
        for idx, layer in enumerate(_module_sequence(getattr(decode_head, "fusion_layers", None))):
            modules[f"decode_head.fusion_{idx}"] = layer
        for idx, layer in enumerate(_module_sequence(getattr(decode_head, "linear_c", None))):
            modules[f"decode_head.linear_c_{idx}"] = layer
        linear_fuse = getattr(decode_head, "linear_fuse", None)
        if isinstance(linear_fuse, nn.Module):
            modules["decode_head.linear_fuse"] = linear_fuse
        classifier = getattr(decode_head, "classifier", None)
        if isinstance(classifier, nn.Module):
            modules["decode_head.classifier"] = classifier
        linear_pred = getattr(decode_head, "linear_pred", None)
        if isinstance(linear_pred, nn.Module):
            modules["decode_head.linear_pred"] = linear_pred
        return modules

    def _project_fuse_modules(self, prefix: str, decoder: nn.Module) -> Dict[str, nn.Module]:
        modules: "OrderedDict[str, nn.Module]" = OrderedDict()
        for idx, layer in enumerate(_module_sequence(getattr(decoder, "projections", None))):
            modules[f"{prefix}.projection_{idx}"] = layer
        fuse = getattr(decoder, "fuse", None)
        if isinstance(fuse, nn.Module):
            modules[f"{prefix}.fuse"] = fuse
        return modules

    def target_modules(self) -> Dict[str, nn.Module]:
        decode_head = getattr(self.model, "decode_head", None)
        if decode_head is not None:
            modules = self._decode_head_modules(decode_head)
            if not modules:
                raise AdapterResolutionError("Decode head does not expose supported target modules.")
            return modules

        modules: "OrderedDict[str, nn.Module]" = OrderedDict()
        decoder = getattr(self.model, "decoder", None)
        if decoder is not None:
            modules.update(self._project_fuse_modules("decoder", decoder))
        for name in ("decoder_a", "decoder_b"):
            decoder_variant = getattr(self.model, name, None)
            if decoder_variant is not None:
                modules.update(self._project_fuse_modules(name, decoder_variant))
        for name in ("head", "head_a", "head_b"):
            head = getattr(self.model, name, None)
            classifier = getattr(head, "classifier", None)
            if isinstance(classifier, nn.Module):
                modules[f"{name}.classifier"] = classifier
        if not modules:
            raise AdapterResolutionError(
                "Model exposes neither `decode_head` nor a `decoder`/`decoder_a`+`decoder_b` with "
                "`projections`/`fuse` and a `head`/`head_a`+`head_b` classifier."
            )
        return modules

    def target_names(self) -> List[str]:
        return list(self.target_modules().keys())

    def target_parameters(self, target_name: str) -> List[nn.Parameter]:
        self.validate_target(target_name)
        module = self.target_modules()[target_name]
        params = [param for param in module.parameters() if param.requires_grad]
        if not params:
            raise AdapterResolutionError(f"Target '{target_name}' has no trainable parameters.")
        return params


def auto_select_adapter(model: nn.Module) -> BaseSegmentationAdapter:
    model_name = model.__class__.__name__.lower()
    if hasattr(model, "decode_head"):
        return SegFormerAdapter(model)
    decoder = getattr(model, "decoder", None)
    has_decoder_blocks = hasattr(model, "decoder_blocks") or any(
        hasattr(decoder, attribute) for attribute in ("blocks", "decoder_blocks", "stages", "layers")
    )
    if has_decoder_blocks:
        has_cbam = "cbam" in model_name or any(
            hasattr(candidate, attribute)
            for candidate in (model, decoder)
            for attribute in ("decoder_cbam", "cbam_blocks", "attention_blocks")
        )
        if has_cbam:
            return UNetCBAMAdapter(model)
        return UNetAdapter(model)
    has_project_fuse_decoder = any(
        hasattr(candidate, "projections") and hasattr(candidate, "fuse")
        for candidate in (decoder, getattr(model, "decoder_a", None), getattr(model, "decoder_b", None))
    )
    if has_project_fuse_decoder:
        return SegFormerAdapter(model)
    raise AdapterResolutionError(
        "Could not determine adapter type. Expected a supported U-Net decoder layout, `decode_head`, "
        "or a `decoder`/`decoder_a`+`decoder_b` with `projections`/`fuse`."
    )


def parameter_names_for_target(model: nn.Module, parameters: Sequence[nn.Parameter]) -> List[str]:
    by_id = {id(param): name for name, param in model.named_parameters()}
    return [by_id[id(param)] for param in parameters if id(param) in by_id]
