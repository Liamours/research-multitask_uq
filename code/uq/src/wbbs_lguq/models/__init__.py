"""Model adapters for uncertainty quantification."""

from wbbs_lguq.models.adapters import (
    AdapterResolutionError,
    BaseSegmentationAdapter,
    SegFormerAdapter,
    UNetAdapter,
    UNetCBAMAdapter,
    auto_select_adapter,
    parameter_names_for_target,
)

__all__ = [
    "AdapterResolutionError",
    "BaseSegmentationAdapter",
    "SegFormerAdapter",
    "UNetAdapter",
    "UNetCBAMAdapter",
    "auto_select_adapter",
    "parameter_names_for_target",
]
