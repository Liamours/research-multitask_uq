"""Create publication-style held-out nnunet_multihead LGUQ statistical PNG figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from wbbs_lguq.paths import WBBS_FILTERING


LGUQ_TEST_ROOT = WBBS_FILTERING / "nnunet_multihead" / "lguq" / "test"
OUTPUT_DIRECTORY = LGUQ_TEST_ROOT / "statistics"
CONFIGURATIONS = (
    ("anterior", "any", "A / any"),
    ("anterior", "benign", "A / benign"),
    ("anterior", "malignant", "A / malignant"),
    ("posterior", "any", "P / any"),
    ("posterior", "benign", "P / benign"),
    ("posterior", "malignant", "P / malignant"),
)


def _configure_matplotlib() -> None:
    """Fail rather than silently substituting a non-requested publication font."""
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError("Times New Roman is required for these figures.") from error
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.weight": "normal",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _load_summary(view: str, target: str) -> dict[str, object]:
    path = LGUQ_TEST_ROOT / view / target / "summary.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid LGUQ test summary: {path}") from error


def _load_inference() -> dict[tuple[str, str], dict[str, object]]:
    path = LGUQ_TEST_ROOT / "significance" / "paired_case_inference.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["rows"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid paired inference output: {path}") from error
    return {
        (str(row["view"]), str(row["lesion_target"])): row
        for row in rows
        if row.get("metric") == "dice"
    }


def _plot_performance(rows: list[dict[str, object]], output: Path) -> None:
    baseline = "#262626"
    after = plt.get_cmap("viridis")(0.60)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    x = np.arange(len(rows))
    width = 0.36
    labels = [str(row["label"]) for row in rows]
    panels = (
        (axes[0], "dice", "Macro Dice", (0.0, 1.0), "{:.2f}"),
        (axes[1], "fp", "False-positive regions per case", (0.0, 1.0), "{:.2f}"),
    )
    for axis, key, ylabel, ylim, formatter in panels:
        before = np.asarray([float(row[f"{key}_before"]) for row in rows])
        filtered = np.asarray([float(row[f"{key}_after"]) for row in rows])
        axis.bar(x - width / 2, before, width, color=baseline, label="Baseline")
        axis.bar(x + width / 2, filtered, width, color=after, label="After LGUQ")
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, labels, rotation=32, ha="right")
        axis.set_ylim(*ylim)  # Fair comparison: every performance axis includes zero.
        axis.grid(axis="y", color="#D0D0D0", linewidth=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for index, value in enumerate(filtered):
            axis.text(index + width / 2, min(ylim[1] - 0.025, value + 0.025), formatter.format(value), ha="center", va="bottom")
        if key == "dice":
            for index, row in enumerate(rows):
                if float(row["dice_fdr_q"]) < 0.05:
                    axis.text(index, 0.965, "*", ha="center", va="top", color=after, fontsize=14)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].text(0.99, 0.91, "* FDR-adjusted q < 0.05", transform=axes[0].transAxes, ha="right", va="bottom")
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def _plot_score_histogram(tp_scores: list[float], fp_scores: list[float], output: Path) -> None:
    baseline = "#262626"
    false_positive = plt.get_cmap("viridis")(0.70)
    figure, axis = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    bins = np.arange(0.0, 3.21, 0.2)
    axis.hist(tp_scores, bins=bins, color=baseline, alpha=0.72, label=f"Overlap with ground truth (n = {len(tp_scores):,})")
    axis.hist(fp_scores, bins=bins, color=false_positive, alpha=0.78, label=f"False-positive region (n = {len(fp_scores):,})")
    axis.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Frozen P95 threshold = 1.0")
    axis.set_xlim(0.0, 3.2)
    axis.set_ylim(bottom=0.0)  # No truncated count axis.
    axis.set_xlabel("Normalized LGUQ score")
    axis.set_ylabel("Predicted regions")
    axis.grid(axis="y", color="#D0D0D0", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def _plot_dice_effects(rows: list[dict[str, object]], output: Path) -> None:
    viridis = plt.get_cmap("viridis")
    labels = [str(row["label"]) for row in rows]
    changes = np.asarray([float(row["dice_change"]) for row in rows])
    lower = np.asarray([float(row["dice_ci_low"]) for row in rows])
    upper = np.asarray([float(row["dice_ci_high"]) for row in rows])
    q_values = np.asarray([float(row["dice_fdr_q"]) for row in rows])
    colors = [viridis(0.72) if q < 0.05 else viridis(0.33) for q in q_values]
    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    y = np.arange(len(rows))
    axis.errorbar(
        changes,
        y,
        xerr=np.vstack((changes - lower, upper - changes)),
        fmt="none",
        ecolor="#262626",
        capsize=3,
        linewidth=1,
        zorder=1,
    )
    axis.scatter(changes, y, color=colors, s=42, zorder=2)
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Paired mean Dice change (after − before)")
    axis.set_xlim(-0.01, 0.07)  # Includes the no-effect baseline.
    axis.grid(axis="x", color="#D0D0D0", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for position, q_value in zip(y, q_values):
        axis.text(0.069, position, f"q={q_value:.3f}", ha="right", va="center")
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    _configure_matplotlib()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    inference = _load_inference()
    rows: list[dict[str, object]] = []
    tp_scores: list[float] = []
    fp_scores: list[float] = []
    for view, target, label in CONFIGURATIONS:
        summary = _load_summary(view, target)
        dice = inference[(view, target)]
        rows.append(
            {
                "label": label,
                "dice_before": summary["before"]["dice"],
                "dice_after": summary["after"]["dice"],
                "fp_before": summary["false_positives_per_case_before"],
                "fp_after": summary["false_positives_per_case_after"],
                "dice_change": dice["mean_change"],
                "dice_ci_low": dice["bootstrap_ci_low"],
                "dice_ci_high": dice["bootstrap_ci_high"],
                "dice_fdr_q": dice["permutation_p_value_fdr_bh"],
            }
        )
        records_path = LGUQ_TEST_ROOT / view / target / "filtered_records.jsonl"
        for line in records_path.read_text(encoding="utf-8").splitlines():
            for region in json.loads(line)["regions"]:
                destination = tp_scores if int(region["ground_truth_overlap_pixels"]) > 0 else fp_scores
                destination.append(float(region["normalized_score"]))
    _plot_performance(rows, OUTPUT_DIRECTORY / "nnunet_multihead_lguq_test_performance.png")
    _plot_score_histogram(tp_scores, fp_scores, OUTPUT_DIRECTORY / "nnunet_multihead_lguq_test_score_distribution.png")
    _plot_dice_effects(rows, OUTPUT_DIRECTORY / "nnunet_multihead_lguq_test_dice_effects.png")
    (OUTPUT_DIRECTORY / "manifest.json").write_text(
        json.dumps(
            {
                "model": "nnunet_multihead",
                "split": "test",
                "font": "Times New Roman",
                "palette": "black/white with viridis emphasis",
                "figures": [
                    "nnunet_multihead_lguq_test_performance.png",
                    "nnunet_multihead_lguq_test_score_distribution.png",
                    "nnunet_multihead_lguq_test_dice_effects.png",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
