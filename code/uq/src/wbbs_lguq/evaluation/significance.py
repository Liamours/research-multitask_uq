"""Paired case-level inference: before/after filtering, and cross-model comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairedMeanInference:
    """Case-paired mean change with non-parametric uncertainty estimates."""

    case_count: int
    mean_before: float
    mean_after: float
    mean_change: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    permutation_p_value_two_sided: float


def _paired_differences(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    baseline = np.asarray(before, dtype=np.float64)
    filtered = np.asarray(after, dtype=np.float64)
    if baseline.ndim != 1 or filtered.ndim != 1 or baseline.shape != filtered.shape:
        raise ValueError("before and after must be equally shaped one-dimensional arrays.")
    if baseline.size == 0 or not np.isfinite(baseline).all() or not np.isfinite(filtered).all():
        raise ValueError("before and after must be non-empty and finite.")
    return filtered - baseline


def paired_sign_flip_p_value(
    before: np.ndarray,
    after: np.ndarray,
    *,
    permutations: int = 20_000,
    seed: int = 0,
) -> float:
    """Two-sided paired randomization p-value for the mean filtering change.

    Case labels are not exchangeable because every case has a matched baseline
    and filtered prediction. Under the no-effect null, random sign flips of
    the paired changes are valid without assuming normally distributed Dice or
    region counts.
    """
    if permutations <= 0:
        raise ValueError("permutations must be positive.")
    differences = _paired_differences(before, after)
    observed = abs(float(differences.mean()))
    if observed == 0.0:
        return 1.0
    generator = np.random.default_rng(seed)
    exceedances = 0
    remaining = permutations
    chunk_size = 2_000
    while remaining:
        count = min(chunk_size, remaining)
        signs = generator.integers(0, 2, size=(count, differences.size), dtype=np.int8)
        signs = signs * 2 - 1
        null_means = (signs @ differences) / differences.size
        exceedances += int(np.count_nonzero(np.abs(null_means) >= observed))
        remaining -= count
    return (exceedances + 1) / (permutations + 1)


def paired_bootstrap_mean_ci(
    before: np.ndarray,
    after: np.ndarray,
    *,
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile confidence interval for the paired mean change."""
    if resamples <= 0:
        raise ValueError("resamples must be positive.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one.")
    differences = _paired_differences(before, after)
    generator = np.random.default_rng(seed)
    sampled_means = np.empty(resamples, dtype=np.float64)
    offset = 0
    chunk_size = 1_000
    while offset < resamples:
        count = min(chunk_size, resamples - offset)
        indices = generator.integers(0, differences.size, size=(count, differences.size))
        sampled_means[offset : offset + count] = differences[indices].mean(axis=1)
        offset += count
    lower = (1.0 - confidence) / 2.0
    return (float(np.quantile(sampled_means, lower)), float(np.quantile(sampled_means, 1.0 - lower)))


def paired_mean_inference(
    before: np.ndarray,
    after: np.ndarray,
    *,
    permutations: int = 20_000,
    bootstrap_resamples: int = 10_000,
    seed: int = 0,
) -> PairedMeanInference:
    """Compute paired case-level change, CI, and two-sided p-value."""
    differences = _paired_differences(before, after)
    ci_low, ci_high = paired_bootstrap_mean_ci(
        before,
        after,
        resamples=bootstrap_resamples,
        seed=seed,
    )
    return PairedMeanInference(
        case_count=int(differences.size),
        mean_before=float(np.mean(before)),
        mean_after=float(np.mean(after)),
        mean_change=float(np.mean(differences)),
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        permutation_p_value_two_sided=paired_sign_flip_p_value(
            before,
            after,
            permutations=permutations,
            seed=seed,
        ),
    )


def bootstrap_ci(
    values: np.ndarray,
    statistic_fn=np.mean,
    *,
    resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for an arbitrary single-sample statistic.

    ``values`` must be one row per independent unit (e.g. one row per case); resampling pixels
    or sub-case measurements directly is invalid since those aren't independent. ``statistic_fn``
    takes the resampled array (or arrays, if ``values`` is a tuple of equal-length arrays sharing
    the same resampled indices, e.g. paired per-case columns for a correlation) and returns a
    scalar.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one.")
    if resamples <= 0:
        raise ValueError("resamples must be positive.")

    is_multi = isinstance(values, tuple)
    arrays = values if is_multi else (values,)
    arrays = tuple(np.asarray(a, dtype=np.float64) for a in arrays)
    n = arrays[0].shape[0]
    if n == 0 or any(a.shape[0] != n for a in arrays):
        raise ValueError("values must be non-empty and, if a tuple, equal-length arrays.")

    generator = np.random.default_rng(seed)
    sampled_statistics = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        indices = generator.integers(0, n, size=n)
        resampled = tuple(a[indices] for a in arrays)
        sampled_statistics[i] = statistic_fn(*resampled) if is_multi else statistic_fn(resampled[0])

    lower = (1.0 - confidence) / 2.0
    return (float(np.quantile(sampled_statistics, lower)), float(np.quantile(sampled_statistics, 1.0 - lower)))


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted p-values in original order."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("p_values must be a non-empty finite one-dimensional array.")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("p_values must be within [0, 1].")
    order = np.argsort(values)
    ranked = values[order]
    count = ranked.size
    adjusted_ranked = ranked * count / np.arange(1, count + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def wilcoxon_signed_rank_p_value(before: np.ndarray, after: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value for cross-model comparison.

    Unlike :func:`paired_sign_flip_p_value` (a randomization test over the mean
    change), this is the standard rank-based Wilcoxon signed-rank test, for
    contexts (such as architecture-vs-architecture comparison) where that
    specific named test is required. ``scipy`` is imported lazily so the rest
    of this module stays usable without it.
    """

    try:
        from scipy.stats import wilcoxon
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("wilcoxon_signed_rank_p_value requires scipy.") from error

    differences = _paired_differences(before, after)
    if np.all(differences == 0.0):
        return 1.0
    result = wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
    return float(result.pvalue)


@dataclass(frozen=True)
class DeLongResult:
    """Paired comparison of two ROC AUCs computed on the same samples."""

    auc_a: float
    auc_b: float
    difference: float
    standard_error: float
    z_statistic: float
    p_value: float
    positive_count: int
    negative_count: int


def _midrank(values: np.ndarray) -> np.ndarray:
    """Mid-ranks, averaging ranks within tied groups. Ranks are 1-based."""
    order = np.argsort(values)
    sorted_values = values[order]
    count = values.size
    ranks_sorted = np.empty(count, dtype=np.float64)
    index = 0
    while index < count:
        end = index
        while end < count and sorted_values[end] == sorted_values[index]:
            end += 1
        ranks_sorted[index:end] = 0.5 * (index + end - 1) + 1
        index = end
    ranks = np.empty(count, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def delong_roc_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    is_positive: np.ndarray,
) -> DeLongResult:
    """Two-sided DeLong test for two correlated ROC AUCs on the same samples.

    Use this when two scoring methods rank the *same* objects and the question is whether their
    AUCs differ. A paired test over per-configuration means cannot answer that: it treats each
    configuration as a single observation and discards the per-object correlation between the two
    scores, which is exactly the structure DeLong exploits.

    ``scores_a`` and ``scores_b`` are higher-is-more-positive, and ``is_positive`` marks the class
    the score is high for. This function cannot detect a flipped orientation; it would simply report
    an AUC below 0.5.

    **Bridge to** :func:`wbbs_lguq.evaluation.discrimination.region_roc_auc`, which this repo already
    uses and which takes the opposite convention. That function is documented as the probability a
    false-positive region outscores a true-positive one, so its positive class is "is a false
    positive" while its argument is named ``is_true_positive``. To reproduce it here, negate the
    label vector::

        region_roc_auc(scores, is_true_positive)
            == delong_roc_test(scores, scores, ~is_true_positive).auc_a

    Passing the same label vector to both returns complementary values, 0.71 against 0.29, which
    would invert the conclusion without raising anything. A test pins this relationship.

    Implements the fast algorithm of Sun and Xu (2014), which is O(n log n) through mid-ranks rather
    than the O(n^2) pairwise form, because this project's sweeps carry tens of thousands of regions.
    """
    score_a = np.asarray(scores_a, dtype=np.float64)
    score_b = np.asarray(scores_b, dtype=np.float64)
    labels = np.asarray(is_positive)

    if score_a.ndim != 1 or score_b.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must be one-dimensional.")
    if not (score_a.size == score_b.size == labels.size):
        raise ValueError("scores_a, scores_b, and is_positive must have the same length.")
    if not np.isfinite(score_a).all() or not np.isfinite(score_b).all():
        raise ValueError("scores must be finite.")

    labels = labels.astype(bool)
    positive_count = int(labels.sum())
    negative_count = int((~labels).sum())
    if positive_count < 2 or negative_count < 2:
        raise ValueError(
            "DeLong needs at least 2 positive and 2 negative samples to estimate a variance; "
            f"got {positive_count} positive and {negative_count} negative."
        )

    # Rows are the two methods; columns are samples with positives first.
    stacked = np.vstack((score_a, score_b))
    ordered = np.hstack((stacked[:, labels], stacked[:, ~labels]))
    positives = ordered[:, :positive_count]
    negatives = ordered[:, positive_count:]

    midrank_positive = np.vstack([_midrank(positives[row]) for row in range(2)])
    midrank_negative = np.vstack([_midrank(negatives[row]) for row in range(2)])
    midrank_all = np.vstack([_midrank(ordered[row]) for row in range(2)])

    aucs = (
        midrank_all[:, :positive_count].sum(axis=1) / positive_count / negative_count
        - (positive_count + 1.0) / (2.0 * negative_count)
    )
    # Structural components: v01 over positives, v10 over negatives.
    v01 = (midrank_all[:, :positive_count] - midrank_positive) / negative_count
    v10 = 1.0 - (midrank_all[:, positive_count:] - midrank_negative) / positive_count

    covariance = np.cov(v01) / positive_count + np.cov(v10) / negative_count
    contrast = np.array([1.0, -1.0])
    variance = float(contrast @ covariance @ contrast)

    difference = float(aucs[0] - aucs[1])
    if variance <= 0.0:
        # Identical rankings give a zero-variance contrast; the AUCs cannot differ.
        standard_error = 0.0
        z_statistic = 0.0
        p_value = 1.0
    else:
        try:
            from scipy.stats import norm
        except ImportError as error:  # pragma: no cover - dependency failure path
            raise ImportError("delong_roc_test requires scipy.") from error

        standard_error = float(np.sqrt(variance))
        z_statistic = difference / standard_error
        p_value = float(2.0 * norm.sf(abs(z_statistic)))

    return DeLongResult(
        auc_a=float(aucs[0]),
        auc_b=float(aucs[1]),
        difference=difference,
        standard_error=standard_error,
        z_statistic=z_statistic,
        p_value=p_value,
        positive_count=positive_count,
        negative_count=negative_count,
    )


@dataclass(frozen=True)
class FriedmanNemenyiResult:
    """Omnibus Friedman test plus the Nemenyi critical difference for its post-hoc."""

    case_count: int
    model_count: int
    statistic: float
    p_value: float
    average_ranks: np.ndarray
    critical_difference: float
    alpha: float


def friedman_nemenyi(scores: np.ndarray, alpha: float = 0.05) -> FriedmanNemenyiResult:
    """Compare three or more models on a per-case metric, with a post-hoc critical difference.

    ``scores`` is ``[n_cases, k_models]`` of a higher-is-better per-case metric (Dice, IoU,
    region F1). Rows are the paired unit, so every model must be scored on the same cases in
    the same order.

    This is the Demsar (2006) protocol for comparing multiple methods over multiple
    datasets, applied here with cases in the role of datasets. The Friedman test is the
    rank-based omnibus alternative to a repeated-measures ANOVA and assumes nothing about
    the metric's distribution, which matters because Dice on this data is heavily
    zero-and-one inflated. Two models differ at ``alpha`` when their average ranks differ by
    more than the returned ``critical_difference``.

    Ranks are computed so that rank 1 is the best model on a case, matching how Demsar
    reports them; ``average_ranks`` is therefore lower-is-better.

    Caveat worth carrying into any write-up: this is a rank test, so it responds to how
    *consistently* one model beats another and not to by how much. A model ahead by 0.0001
    Dice on every single case earns the same separation as one ahead by 0.2. Always report
    the effect size alongside the ranks, never the ranks alone.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("scores must be a two-dimensional [cases, models] array.")
    case_count, model_count = values.shape
    if model_count < 3:
        raise ValueError("friedman_nemenyi requires at least 3 models; use Wilcoxon for 2.")
    if case_count < 2:
        raise ValueError("friedman_nemenyi requires at least 2 cases.")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite; drop or impute missing cases before calling.")

    try:
        from scipy.stats import friedmanchisquare, rankdata, studentized_range
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("friedman_nemenyi requires scipy.") from error

    statistic, p_value = friedmanchisquare(*[values[:, index] for index in range(model_count)])
    # Negate so rank 1 is the highest score; rankdata ranks ascending.
    average_ranks = rankdata(-values, axis=1).mean(axis=0)

    critical_value = float(studentized_range.ppf(1.0 - alpha, model_count, np.inf)) / np.sqrt(2.0)
    critical_difference = critical_value * np.sqrt(
        model_count * (model_count + 1) / (6.0 * case_count)
    )

    return FriedmanNemenyiResult(
        case_count=case_count,
        model_count=model_count,
        statistic=float(statistic),
        p_value=float(p_value),
        average_ranks=average_ranks,
        critical_difference=float(critical_difference),
        alpha=alpha,
    )


def cochrans_q_test(outcomes: np.ndarray) -> tuple[float, float, int]:
    """Cochran's Q test for 3+ paired binary outcomes on the same subjects.

    ``outcomes`` is ``[n_subjects, k_treatments]`` of 0/1 values (for example,
    one row per case, one column per model, 1 if that model detected the
    lesion in that case). Returns ``(Q_statistic, p_value, degrees_of_freedom)``
    with ``degrees_of_freedom = k_treatments - 1``. ``scipy`` is imported
    lazily for the chi-square p-value only.
    """

    values = np.asarray(outcomes)
    if values.ndim != 2:
        raise ValueError("outcomes must be a two-dimensional [subjects, treatments] array.")
    subject_count, treatment_count = values.shape
    if subject_count == 0 or treatment_count < 3:
        raise ValueError("Cochran's Q requires at least one subject and at least 3 treatments.")
    unique_values = np.unique(values)
    if not np.all(np.isin(unique_values, (0, 1))):
        raise ValueError("outcomes must contain only 0/1 values.")

    column_sums = values.sum(axis=0)
    row_sums = values.sum(axis=1)
    total = column_sums.sum()
    denominator = treatment_count * row_sums.sum() - np.sum(row_sums**2)
    if denominator == 0.0:
        # Every subject succeeded (or failed) on every treatment: no variability to test.
        return 0.0, 1.0, treatment_count - 1

    statistic = (treatment_count - 1) * (
        treatment_count * np.sum(column_sums**2) - total**2
    ) / denominator

    try:
        from scipy.stats import chi2
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("cochrans_q_test requires scipy.") from error

    degrees_of_freedom = treatment_count - 1
    p_value = float(chi2.sf(statistic, degrees_of_freedom))
    return float(statistic), p_value, degrees_of_freedom


def mcnemar_exact_test(outcomes: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar's test for 2 paired binary outcomes on the same subjects.

    ``outcomes`` is ``[n_subjects, 2]`` of 0/1 values (for example, one row per
    case, column 0 for model A and column 1 for model B, 1 if that model
    detected the lesion in that case). Returns ``(a_only, b_only, p_value)``:
    counts of subjects where exactly one model succeeded, and the two-sided
    exact binomial p-value on those discordant pairs. This is the 2-treatment
    case :func:`cochrans_q_test` explicitly declines to handle (its own chi-square
    approximation is unreliable for the typically small discordant counts here);
    an exact test needs no such assumption.
    """

    values = np.asarray(outcomes)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("outcomes must be a two-dimensional [subjects, 2] array.")
    if values.shape[0] == 0:
        raise ValueError("McNemar's test requires at least one subject.")
    unique_values = np.unique(values)
    if not np.all(np.isin(unique_values, (0, 1))):
        raise ValueError("outcomes must contain only 0/1 values.")

    a_only = int(np.sum((values[:, 0] == 1) & (values[:, 1] == 0)))
    b_only = int(np.sum((values[:, 0] == 0) & (values[:, 1] == 1)))

    if a_only + b_only == 0:
        return a_only, b_only, 1.0

    try:
        from scipy.stats import binomtest
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("mcnemar_exact_test requires scipy.") from error

    p_value = float(binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue)
    return a_only, b_only, p_value
