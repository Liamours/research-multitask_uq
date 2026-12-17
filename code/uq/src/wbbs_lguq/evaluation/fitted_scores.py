"""Region scores that need a statistic fitted on validation before they can score test.

Three of the comparison methods are not pure functions of one image:

- Standardized max logits (Jung et al., ICCV 2021) needs per-class logit
  statistics, because raw max-logit scale differs between classes.
- Mahalanobis distance (Lee et al., NeurIPS 2018) needs class-conditional
  Gaussians over decoder features.
- MetaSeg (Rottmann et al., arXiv:1811.00648) needs a meta-classifier trained to
  predict whether a predicted segment is a false positive.

All three fit on the validation split only, which is the same split that supplies
the P95 reference for the frozen filtering rule, so no test information enters
any of them. Implementations use NumPy alone: the SegFormer environment has no
SciPy or scikit-learn, and every method here has to run on both backends.

Score direction is uniform with the rest of the comparison: larger means more
uncertain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class StandardizedMaxLogit:
    """Per-class standardization of the region mean max-logit.

    Jung et al. standardize each predicted class separately because max-logit
    magnitude is class-dependent, so a single threshold across classes compares
    incomparable quantities. Uncertainty is the negated standardized value: a
    logit far above its class mean is confident.
    """

    class_means: dict[int, float]
    class_stds: dict[int, float]
    fallback_mean: float
    fallback_std: float

    @classmethod
    def fit(cls, logits: Sequence[float], classes: Sequence[int]) -> "StandardizedMaxLogit":
        values = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(classes, dtype=np.int64)
        if values.size == 0 or values.shape != labels.shape:
            raise ValueError("logits and classes must be equally shaped and non-empty.")
        means: dict[int, float] = {}
        stds: dict[int, float] = {}
        for class_index in np.unique(labels):
            selected = values[labels == class_index]
            means[int(class_index)] = float(selected.mean())
            # A single-member class has no spread; fall back to the pooled scale
            # rather than dividing by zero.
            stds[int(class_index)] = float(selected.std()) if selected.size > 1 else 0.0
        pooled = float(values.std())
        return cls(
            class_means=means,
            class_stds=stds,
            fallback_mean=float(values.mean()),
            fallback_std=pooled if pooled > 0 else 1.0,
        )

    def score(self, logits: Sequence[float], classes: Sequence[int]) -> list[float]:
        values = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(classes, dtype=np.int64)
        out: list[float] = []
        for value, label in zip(values, labels):
            mean = self.class_means.get(int(label), self.fallback_mean)
            std = self.class_stds.get(int(label), 0.0) or self.fallback_std
            out.append(float(-(value - mean) / std))
        return out


@dataclass(frozen=True)
class MahalanobisScore:
    """Class-conditional Gaussians with a shared covariance over decoder features.

    Lee et al. fit one Gaussian per class with a tied covariance and score by the
    smallest Mahalanobis distance to any class centroid. Fitting uses the region's
    predicted class, since ground-truth class is not available at inference time
    for a region that may be a false positive.
    """

    means: dict[int, np.ndarray]
    precision: np.ndarray

    @classmethod
    def fit(
        cls,
        features: Sequence[Sequence[float]],
        classes: Sequence[int],
        shrinkage: float = 1e-3,
    ) -> "MahalanobisScore":
        matrix = np.asarray(features, dtype=np.float64)
        labels = np.asarray(classes, dtype=np.int64)
        if matrix.ndim != 2 or matrix.shape[0] != labels.size or matrix.shape[0] == 0:
            raise ValueError("features must be [N, F] and align with classes.")
        means: dict[int, np.ndarray] = {}
        centered = np.empty_like(matrix)
        for class_index in np.unique(labels):
            selector = labels == class_index
            mean = matrix[selector].mean(axis=0)
            means[int(class_index)] = mean
            centered[selector] = matrix[selector] - mean
        covariance = centered.T @ centered / float(matrix.shape[0])
        # Ridge the covariance so it inverts even when features outnumber regions.
        covariance += shrinkage * np.trace(covariance) / covariance.shape[0] * np.eye(covariance.shape[0])
        return cls(means=means, precision=np.linalg.pinv(covariance))

    def score(self, features: Sequence[Sequence[float]]) -> list[float]:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.size == 0:
            return []
        distances = []
        for mean in self.means.values():
            delta = matrix - mean
            distances.append(np.einsum("ij,jk,ik->i", delta, self.precision, delta))
        return [float(value) for value in np.min(np.stack(distances, axis=0), axis=0)]


@dataclass(frozen=True)
class MetaSegClassifier:
    """Ridge-regularized logistic regression predicting that a segment is a false positive.

    Rottmann et al. use a logistic model over aggregated dispersion measures plus
    geometry. Fitted by Newton steps on the penalized likelihood, which converges
    in a handful of iterations at this feature count and needs no external
    optimizer.
    """

    weights: np.ndarray
    bias: float
    feature_mean: np.ndarray
    feature_std: np.ndarray

    @classmethod
    def fit(
        cls,
        features: Sequence[Sequence[float]],
        is_false_positive: Sequence[bool],
        ridge: float = 1.0,
        iterations: int = 50,
    ) -> "MetaSegClassifier":
        matrix = np.asarray(features, dtype=np.float64)
        target = np.asarray(is_false_positive, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != target.size or matrix.shape[0] == 0:
            raise ValueError("features must be [N, F] and align with labels.")
        if np.unique(target).size < 2:
            raise ValueError("MetaSeg needs both false-positive and true-positive segments.")
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        std[std == 0] = 1.0
        standardized = (matrix - mean) / std
        design = np.hstack([standardized, np.ones((standardized.shape[0], 1))])
        coefficients = np.zeros(design.shape[1])
        penalty = ridge * np.eye(design.shape[1])
        penalty[-1, -1] = 0.0  # never penalize the intercept
        for _ in range(iterations):
            predictions = 1.0 / (1.0 + np.exp(-design @ coefficients))
            gradient = design.T @ (predictions - target) + penalty @ coefficients
            weights = np.clip(predictions * (1.0 - predictions), 1e-8, None)
            hessian = design.T @ (design * weights[:, None]) + penalty
            step = np.linalg.solve(hessian, gradient)
            coefficients -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        return cls(
            weights=coefficients[:-1],
            bias=float(coefficients[-1]),
            feature_mean=mean,
            feature_std=std,
        )

    def score(self, features: Sequence[Sequence[float]]) -> list[float]:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.size == 0:
            return []
        standardized = (matrix - self.feature_mean) / self.feature_std
        logit = standardized @ self.weights + self.bias
        return [float(value) for value in 1.0 / (1.0 + np.exp(-logit))]
