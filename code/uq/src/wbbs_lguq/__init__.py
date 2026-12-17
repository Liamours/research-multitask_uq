"""WBBS uncertainty quantification package."""

from wbbs_lguq.common import NormalizationError, RegionScore
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter,
    WBBSUQRunner,
    default_wbbs_model_specs,
    get_wbbs_model_spec,
    load_wbbs_nnunet_model,
    prepare_wbbs_pair,
)
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.metrics.segmentation import DiceComparison, compare_filtering_dice, dice_score
from wbbs_lguq.models.adapters import (
    AdapterResolutionError,
    SegFormerAdapter,
    UNetAdapter,
    UNetCBAMAdapter,
    auto_select_adapter,
)
from wbbs_lguq.pguq.scorer import PixelGradientsUQ
from wbbs_lguq.postprocess.filtering import FilteringResult, filter_regions_by_uncertainty
from wbbs_lguq.postprocess.regions import Region2D, connected_components_2d

__all__ = [
    "AdapterResolutionError",
    "DiceComparison",
    "FilteringResult",
    "LocalGradientsUQ",
    "NormalizationError",
    "PixelGradientsUQ",
    "Region2D",
    "RegionScore",
    "SegFormerAdapter",
    "UNetAdapter",
    "UNetCBAMAdapter",
    "WBBSLesionAdapter",
    "WBBSUQRunner",
    "auto_select_adapter",
    "compare_filtering_dice",
    "connected_components_2d",
    "dice_score",
    "default_wbbs_model_specs",
    "filter_regions_by_uncertainty",
    "get_wbbs_model_spec",
    "load_wbbs_nnunet_model",
    "prepare_wbbs_pair",
]
