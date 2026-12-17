from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, List, Literal, Optional, Sequence

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from wbbs_lguq.common import RegionScore, normalize_scores
from wbbs_lguq.models.adapters import BaseSegmentationAdapter
from wbbs_lguq.postprocess.regions import connected_components_2d


AuxiliaryTarget = Literal["predicted", "positive_class", "uniform"]


class IncompletePixelScoreMapError(ValueError):
    """Raised when a capped pixel-wise gradient UQ map is used as a complete uncertainty map."""


@dataclass(frozen=True)
class PixelScoreMap:
    """Pixel-wise gradient UQ scores plus explicit coverage metadata.

    The score tensor is deliberately separate from its coverage metadata. Use
    this object, rather than its ``scores`` payload, for pixel-wise gradient UQ downstream work.
    """

    scores: Tensor
    selected_pixel_count: int
    scored_pixel_count: int
    is_complete: bool

    def __post_init__(self) -> None:
        if not isinstance(self.scores, Tensor) or self.scores.ndim != 2:
            raise ValueError("scores must be a 2D torch.Tensor.")
        if self.selected_pixel_count < 0 or self.scored_pixel_count < 0:
            raise ValueError("Pixel counts must be non-negative.")
        if self.scored_pixel_count > self.selected_pixel_count:
            raise ValueError("scored_pixel_count cannot exceed selected_pixel_count.")
        if self.is_complete != (self.scored_pixel_count == self.selected_pixel_count):
            raise ValueError(
                "is_complete must match whether every selected pixel was scored."
            )

    def require_complete(self, purpose: str) -> None:
        """Reject use of a capped map for a downstream decision."""
        if not self.is_complete:
            raise IncompletePixelScoreMapError(
                f"Cannot use a partial pixel-wise gradient UQ map for {purpose}: scored "
                f"{self.scored_pixel_count} of {self.selected_pixel_count} selected pixels. "
                "Use score_full_map() before downstream decisions."
            )

    def for_reporting(self) -> Tensor:
        """Return scores only after confirming they form a complete map."""
        self.require_complete("reporting")
        return self.scores

    def clone(self) -> "PixelScoreMap":
        return replace(self, scores=self.scores.clone())

    def detach(self) -> "PixelScoreMap":
        return replace(self, scores=self.scores.detach())

    def to(self, *args: Any, **kwargs: Any) -> "PixelScoreMap":
        return replace(self, scores=self.scores.to(*args, **kwargs))

    def cpu(self) -> "PixelScoreMap":
        return self.to(device="cpu")


class PixelGradientsUQ:
    """Pixel-wise gradient-norm uncertainty for one 2D segmentation sample.

    Scores are L1 norms of the gradient of a single-pixel cross-entropy loss
    with respect to the selected adapter target.  ``predicted`` follows the
    predicted one-hot auxiliary-label variant of pixel-wise gradient UQ; ``uniform`` exposes its
    uniform-label variant.  ``positive_class`` is useful for lesion-only maps.
    """

    def __init__(
        self,
        adapter: BaseSegmentationAdapter,
        positive_class_index: int = 1,
        eps: float = 1e-8,
        auxiliary_target: AuxiliaryTarget = "predicted",
    ) -> None:
        self.adapter = adapter
        self.positive_class_index = positive_class_index
        self.eps = eps
        self.auxiliary_target = self._validate_auxiliary_target(auxiliary_target)

    @staticmethod
    def _validate_auxiliary_target(auxiliary_target: str) -> AuxiliaryTarget:
        if auxiliary_target not in {"predicted", "positive_class", "uniform"}:
            raise ValueError(
                "auxiliary_target must be one of: predicted, positive_class, uniform"
            )
        return auxiliary_target  # type: ignore[return-value]

    def _validate_mask(self, tensor: Tensor, pixel_mask: Tensor) -> Tensor:
        if tensor.ndim != 4 or tensor.shape[0] != 1:
            raise ValueError("Expected a single BCHW segmentation output [1, C, H, W].")
        if not 0 <= self.positive_class_index < tensor.shape[1]:
            raise ValueError(
                f"positive_class_index={self.positive_class_index} is invalid for "
                f"{tensor.shape[1]} classes."
            )
        mask = pixel_mask.to(dtype=torch.bool, device=tensor.device)
        if mask.ndim != 2 or tuple(mask.shape) != tuple(tensor.shape[-2:]):
            raise ValueError(
                "pixel_mask must have shape [H, W] matching the segmentation output; "
                f"got {tuple(mask.shape)} for {tuple(tensor.shape[-2:])}."
            )
        return mask

    def pixel_target(
        self,
        probabilities: Tensor,
        pixel_mask: Tensor,
        auxiliary_target: Optional[AuxiliaryTarget] = None,
    ) -> Tensor:
        """Return mean auxiliary cross-entropy from probabilities for ``pixel_mask``.

        This convenience method is primarily useful for inspecting the scalar
        target.  Scoring uses logits directly for numerically stable gradients.
        """
        target_kind = self._validate_auxiliary_target(
            auxiliary_target or self.auxiliary_target
        )
        mask = self._validate_mask(probabilities, pixel_mask)
        pixel_probabilities = probabilities[0, :, mask].transpose(0, 1).clamp_min(self.eps)
        if pixel_probabilities.numel() == 0:
            raise ValueError("Pixel mask is empty.")
        if target_kind == "predicted":
            losses = -torch.log(pixel_probabilities.max(dim=1).values)
        elif target_kind == "positive_class":
            losses = -torch.log(pixel_probabilities[:, self.positive_class_index])
        else:
            losses = -torch.log(pixel_probabilities).mean(dim=1)
        return losses.mean()

    def _pixel_losses_from_logits(
        self,
        logits: Tensor,
        pixel_mask: Tensor,
        auxiliary_target: AuxiliaryTarget,
    ) -> Tensor:
        mask = self._validate_mask(logits, pixel_mask)
        pixel_logits = logits[0, :, mask].transpose(0, 1).contiguous()
        if pixel_logits.numel() == 0:
            raise ValueError("Pixel mask is empty.")
        if auxiliary_target == "predicted":
            labels = pixel_logits.detach().argmax(dim=1)
            return functional.cross_entropy(pixel_logits, labels, reduction="none")
        if auxiliary_target == "positive_class":
            labels = torch.full(
                (pixel_logits.shape[0],),
                self.positive_class_index,
                device=logits.device,
                dtype=torch.long,
            )
            return functional.cross_entropy(pixel_logits, labels, reduction="none")
        return -functional.log_softmax(pixel_logits, dim=1).mean(dim=1)

    @staticmethod
    def _gradient_l1_norm(
        loss: Tensor,
        parameters: Sequence[nn.Parameter],
        retain_graph: bool,
    ) -> Tensor:
        gradients = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=retain_graph,
            create_graph=False,
            allow_unused=True,
        )
        gradient_sum = torch.zeros((), device=loss.device, dtype=torch.float32)
        found_gradient = False
        for gradient in gradients:
            if gradient is not None:
                gradient_sum += gradient.detach().abs().sum().float()
                found_gradient = True
        if not found_gradient:
            raise RuntimeError("Selected target parameters do not affect the segmentation output.")
        return gradient_sum

    @staticmethod
    def _batched_gradient_l1_norms(
        losses: Tensor,
        parameters: Sequence[nn.Parameter],
        vjp_batch_size: int,
    ) -> Tensor:
        """Compute exact L1 VJP norms for several scalar losses at once.

        ``is_grads_batched`` vectorizes the VJP dimension.  Chunks bound the
        leading gradient dimension, which keeps memory use explicit while
        avoiding one Python/autograd invocation per selected pixel.
        """
        if losses.ndim != 1 or losses.numel() == 0:
            raise ValueError("losses must be a non-empty 1D tensor.")
        if vjp_batch_size <= 0:
            raise ValueError("vjp_batch_size must be positive.")
        norms = torch.empty(losses.numel(), device=losses.device, dtype=torch.float32)
        for start in range(0, losses.numel(), vjp_batch_size):
            stop = min(start + vjp_batch_size, losses.numel())
            chunk = losses[start:stop]
            chunk_size = int(chunk.numel())
            gradients = torch.autograd.grad(
                chunk,
                parameters,
                grad_outputs=torch.eye(chunk_size, device=losses.device, dtype=losses.dtype),
                retain_graph=stop < losses.numel(),
                create_graph=False,
                allow_unused=True,
                is_grads_batched=True,
            )
            chunk_norms = torch.zeros(chunk_size, device=losses.device, dtype=torch.float32)
            found_gradient = False
            for gradient in gradients:
                if gradient is not None:
                    chunk_norms += gradient.detach().abs().reshape(chunk_size, -1).sum(dim=1).float()
                    found_gradient = True
            if not found_gradient:
                raise RuntimeError("Selected target parameters do not affect the segmentation output.")
            norms[start:stop] = chunk_norms
        return norms

    @staticmethod
    def _require_score_map(pixel_scores: PixelScoreMap) -> PixelScoreMap:
        if not isinstance(pixel_scores, PixelScoreMap):
            raise TypeError(
                "pixel_scores must be a PixelScoreMap; raw tensors do not preserve "
                "pixel-wise gradient UQ completeness metadata."
            )
        return pixel_scores

    def gradient_l1_norm(
        self,
        image: Tensor,
        pixel_mask: Tensor,
        target_name: str,
        auxiliary_target: Optional[AuxiliaryTarget] = None,
    ) -> Tensor:
        """Score one pixel or the mean auxiliary loss over a supplied mask."""
        target_kind = self._validate_auxiliary_target(
            auxiliary_target or self.auxiliary_target
        )
        parameters = self.adapter.target_parameters(target_name)
        with torch.inference_mode(False), torch.enable_grad():
            logits = self.adapter.forward(image)
            losses = self._pixel_losses_from_logits(logits, pixel_mask, target_kind)
            return self._gradient_l1_norm(losses.mean(), parameters, retain_graph=False)

    def score_pixels(
        self,
        image: Tensor,
        prediction_mask: Tensor,
        target_name: str,
        max_pixels: Optional[int] = None,
        auxiliary_target: Optional[AuxiliaryTarget] = None,
        vjp_batch_size: int = 1,
    ) -> PixelScoreMap:
        """Return a sparse-on-background pixel-wise gradient UQ map for selected lesion pixels.

        The segmentation model runs once.  Each selected pixel still requires
        one vector-Jacobian product, so use ``max_pixels`` only for exploratory
        sampling. Capped results are explicit incomplete ``PixelScoreMap``
        objects and are rejected by downstream pixel-wise gradient UQ operations.
        """
        if prediction_mask.ndim != 2:
            raise ValueError(
                f"prediction_mask must have shape [H, W], got {tuple(prediction_mask.shape)}."
            )
        if max_pixels is not None and max_pixels < 0:
            raise ValueError("max_pixels must be non-negative or None.")
        if vjp_batch_size <= 0:
            raise ValueError("vjp_batch_size must be positive.")
        target_kind = self._validate_auxiliary_target(
            auxiliary_target or self.auxiliary_target
        )
        parameters = self.adapter.target_parameters(target_name)

        with torch.inference_mode(False), torch.enable_grad():
            logits = self.adapter.forward(image)
            positive_mask = self._validate_mask(logits, prediction_mask)
            coords = torch.nonzero(positive_mask, as_tuple=False)
            if coords.numel() == 0:
                raise ValueError("prediction_mask contains no selected pixels to score.")
            selected_pixels = len(coords)
            if max_pixels is not None:
                coords = coords[:max_pixels]
            score_map = torch.zeros(
                positive_mask.shape, device=logits.device, dtype=torch.float32
            )
            if coords.numel() == 0:
                return PixelScoreMap(
                    scores=score_map,
                    is_complete=False,
                    scored_pixel_count=0,
                    selected_pixel_count=selected_pixels,
                )

            selected_mask = torch.zeros_like(positive_mask)
            selected_mask[coords[:, 0], coords[:, 1]] = True
            losses = self._pixel_losses_from_logits(logits, selected_mask, target_kind)
            if vjp_batch_size == 1:
                for index, coord in enumerate(coords):
                    score_map[coord[0], coord[1]] = self._gradient_l1_norm(
                        losses[index], parameters, retain_graph=index < len(coords) - 1
                    )
            else:
                score_map[selected_mask] = self._batched_gradient_l1_norms(
                    losses,
                    parameters,
                    vjp_batch_size,
                )
            return PixelScoreMap(
                scores=score_map,
                is_complete=max_pixels is None,
                scored_pixel_count=len(coords),
                selected_pixel_count=selected_pixels,
            )

    def score_full_map(
        self,
        image: Tensor,
        prediction_mask: Tensor,
        target_name: str,
        auxiliary_target: Optional[AuxiliaryTarget] = None,
        vjp_batch_size: int = 1,
    ) -> PixelScoreMap:
        return self.score_pixels(
            image=image,
            prediction_mask=prediction_mask,
            target_name=target_name,
            auxiliary_target=auxiliary_target,
            vjp_batch_size=vjp_batch_size,
        )

    def aggregate_regions_from_pixel_scores(
        self,
        pixel_scores: PixelScoreMap,
        prediction_mask: Tensor,
        target_name: str,
        connectivity: int = 8,
        reduction: str = "mean",
    ) -> List[RegionScore]:
        score_map = self._require_score_map(pixel_scores)
        score_map.require_complete("region aggregation")
        if score_map.scores.ndim != 2 or tuple(score_map.scores.shape) != tuple(prediction_mask.shape):
            raise ValueError("pixel_scores and prediction_mask must be matching 2D tensors.")
        if reduction not in {"mean", "max", "sum"}:
            raise ValueError("reduction must be one of: mean, max, sum")
        regions = connected_components_2d(prediction_mask, connectivity=connectivity)
        region_scores: List[RegionScore] = []
        for region in regions:
            values = score_map.scores[region.mask.to(device=score_map.scores.device)]
            if reduction == "mean":
                score_value = float(values.mean().item())
            elif reduction == "max":
                score_value = float(values.max().item())
            else:
                score_value = float(values.sum().item())
            region_scores.append(
                RegionScore(
                    region_id=region.region_id,
                    area=region.area,
                    bbox=region.bbox,
                    target_name=target_name,
                    score=score_value,
                )
            )
        return region_scores

    def with_normalized_scores(
        self,
        pixel_scores: PixelScoreMap,
        region_scores: Sequence[RegionScore],
        low_uncertainty_scores: Sequence[float],
    ) -> List[RegionScore]:
        self._require_score_map(pixel_scores).require_complete("normalization")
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
