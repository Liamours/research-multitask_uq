from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Dict, List, Sequence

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
        return self.model(image)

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


class UNetAdapter(BaseSegmentationAdapter):
    """Adapter for U-Net-like models exposing `decoder_blocks`."""

    def target_modules(self) -> Dict[str, nn.Module]:
        decoder_blocks = getattr(self.model, "decoder_blocks", None)
        if decoder_blocks is None:
            raise AdapterResolutionError("Model does not expose `decoder_blocks`.")
        return OrderedDict(
            (f"decoder.block_{idx}", block) for idx, block in enumerate(decoder_blocks)
        )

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
    """Adapter for CBAM-augmented U-Net models."""


class SegFormerAdapter(BaseSegmentationAdapter):
    """Adapter for SegFormer-like models exposing a decoder-equivalent `decode_head`."""

    def target_modules(self) -> Dict[str, nn.Module]:
        decode_head = getattr(self.model, "decode_head", None)
        if decode_head is None:
            raise AdapterResolutionError("Model does not expose `decode_head`.")
        modules: "OrderedDict[str, nn.Module]" = OrderedDict()
        fusion_layers = getattr(decode_head, "fusion_layers", None)
        if fusion_layers is not None:
            for idx, layer in enumerate(fusion_layers):
                modules[f"decode_head.fusion_{idx}"] = layer
        linear_fuse = getattr(decode_head, "linear_fuse", None)
        if linear_fuse is not None:
            modules["decode_head.linear_fuse"] = linear_fuse
        classifier = getattr(decode_head, "classifier", None)
        if classifier is not None:
            modules["decode_head.classifier"] = classifier
        if not modules:
            raise AdapterResolutionError("Decode head does not expose supported target modules.")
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
    if hasattr(model, "decoder_blocks"):
        if "cbam" in model_name:
            return UNetCBAMAdapter(model)
        return UNetAdapter(model)
    raise AdapterResolutionError(
        "Could not determine adapter type. Expected `decoder_blocks` or `decode_head`."
    )


def parameter_names_for_target(model: nn.Module, parameters: Sequence[nn.Parameter]) -> List[str]:
    by_id = {id(param): name for name, param in model.named_parameters()}
    return [by_id[id(param)] for param in parameters if id(param) in by_id]
