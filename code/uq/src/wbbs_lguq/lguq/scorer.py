from __future__ import annotations

from typing import List, Sequence

import torch
from torch import Tensor, nn

from wbbs_lguq.common import RegionScore, normalize_scores
from wbbs_lguq.models.adapters import BaseSegmentationAdapter
from wbbs_lguq.postprocess.regions import Region2D, connected_components_2d


class LocalGradientsUQ:
    """Connected-region Local Gradients UQ for 2D segmentation.

    Each region uses Schott et al.'s selected-class, region-mean target and the
    L1 norm of its gradients over adapter-selected trainable parameters.
    """

    def __init__(
        self,
        adapter: BaseSegmentationAdapter,
        positive_class_index: int = 1,
        eps: float = 1e-8,
    ) -> None:
        if eps <= 0:
            raise ValueError("eps must be positive.")
        self.adapter = adapter
        self.positive_class_index = positive_class_index
        self.eps = eps

    def _validate_mask(self, tensor: Tensor, region_mask: Tensor) -> Tensor:
        if tensor.ndim != 4 or tensor.shape[0] != 1:
            raise ValueError("Expected a single BCHW segmentation output [1, C, H, W].")
        if not 0 <= self.positive_class_index < tensor.shape[1]:
            raise ValueError(
                f"positive_class_index={self.positive_class_index} is invalid for "
                f"{tensor.shape[1]} classes."
            )
        # A region may have been extracted inside an outer inference-mode
        # context. Clone it here so boolean indexing can participate in the
        # subsequent gradient-tracked regional target.
        mask = region_mask.detach().to(dtype=torch.bool, device=tensor.device).clone()
        if mask.ndim != 2 or tuple(mask.shape) != tuple(tensor.shape[-2:]):
            raise ValueError(
                "region_mask must have shape [H, W] matching the segmentation output; "
                f"got {tuple(mask.shape)} for {tuple(tensor.shape[-2:])}."
            )
        return mask

    def region_target(self, probabilities: Tensor, region_mask: Tensor) -> Tensor:
        mask = self._validate_mask(probabilities, region_mask)
        class_count = probabilities.shape[1]
        if not torch.any(mask):
            raise ValueError("Region mask is empty.")

        # Eq. (2) in Schott et al. is evaluated over the selected predicted
        # class probability at each voxel in the localized region.  The uniform
        # reference probability is 1 / C, where C is the model class count.
        region_probabilities = probabilities[0, self.positive_class_index][mask]
        uniform_prob = 1.0 / float(class_count)
        log_ratio = torch.log(region_probabilities.clamp_min(self.eps) / uniform_prob)
        return torch.mean(region_probabilities * log_ratio)

    @staticmethod
    def _gradient_l1_norm(
        target: Tensor,
        parameters: Sequence[nn.Parameter],
        retain_graph: bool,
    ) -> Tensor:
        gradients = torch.autograd.grad(
            target,
            parameters,
            retain_graph=retain_graph,
            create_graph=False,
            allow_unused=True,
        )
        gradient_sum = torch.zeros((), device=target.device, dtype=torch.float32)
        found_gradient = False
        for gradient in gradients:
            if gradient is not None:
                gradient_sum += gradient.detach().abs().sum().float()
                found_gradient = True
        if not found_gradient:
            raise RuntimeError("Selected target parameters do not affect the segmentation output.")
        if not torch.isfinite(gradient_sum):
            raise RuntimeError("Local Gradients score is not finite.")
        return gradient_sum

    def gradient_l1_norm(
        self,
        image: Tensor,
        region_mask: Tensor,
        target_name: str,
    ) -> Tensor:
        parameters = self.adapter.target_parameters(target_name)
        with torch.inference_mode(False), torch.enable_grad():
            logits = self.adapter.forward(image)
            probabilities = self.adapter.probabilities(logits)
            target_score = self.region_target(probabilities, region_mask)
            return self._gradient_l1_norm(target_score, parameters, retain_graph=False)

    def score_region(self, image: Tensor, region: Region2D, target_name: str) -> RegionScore:
        gradient_norm = self.gradient_l1_norm(image=image, region_mask=region.mask, target_name=target_name)
        return RegionScore(
            region_id=region.region_id,
            area=region.area,
            bbox=region.bbox,
            target_name=target_name,
            score=float(gradient_norm.detach().cpu().item()),
        )

    def score_regions(
        self,
        image: Tensor,
        prediction_mask: Tensor,
        target_name: str,
        connectivity: int = 8,
    ) -> List[RegionScore]:
        regions = connected_components_2d(prediction_mask, connectivity=connectivity)
        return self.score_regions_from_regions(image=image, regions=regions, target_name=target_name)

    def score_regions_from_regions(
        self,
        image: Tensor,
        regions: Sequence[Region2D],
        target_name: str,
    ) -> List[RegionScore]:
        if not regions:
            return []
        parameters = self.adapter.target_parameters(target_name)
        scores: List[RegionScore] = []
        with torch.inference_mode(False), torch.enable_grad():
            logits = self.adapter.forward(image)
            probabilities = self.adapter.probabilities(logits)
            for index, region in enumerate(regions):
                target_score = self.region_target(probabilities, region.mask)
                gradient_norm = self._gradient_l1_norm(
                    target_score,
                    parameters,
                    retain_graph=index < len(regions) - 1,
                )
                scores.append(
                    RegionScore(
                        region_id=region.region_id,
                        area=region.area,
                        bbox=region.bbox,
                        target_name=target_name,
                        score=float(gradient_norm.detach().cpu().item()),
                    )
                )
        return scores

    def with_normalized_scores(
        self,
        region_scores: Sequence[RegionScore],
        low_uncertainty_scores: Sequence[float],
    ) -> List[RegionScore]:
        normalized = normalize_scores(
            raw_scores=[score.score for score in region_scores],
            low_uncertainty_scores=low_uncertainty_scores,
        )
        return [
            RegionScore(
                region_id=score.region_id,
                area=score.area,
                bbox=score.bbox,
                target_name=score.target_name,
                score=score.score,
                normalized_score=normalized_value,
            )
            for score, normalized_value in zip(region_scores, normalized)
        ]

    @staticmethod
    def normalize_scores(raw_scores: Sequence[float], low_uncertainty_scores: Sequence[float]) -> List[float]:
        return normalize_scores(raw_scores, low_uncertainty_scores)
