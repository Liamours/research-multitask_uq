"""Create complete held-out PGUQ tables and publication-style figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from tqdm import tqdm


from wbbs_lguq.evaluation.pguq_pixels import PixelMapCaseRecord  # noqa: E402
from wbbs_lguq.paths import WBBS_FILTERING


MODELS = (
    ("nnunet_single", "A1"),
    ("nnunetcbam_single", "A1 + CBAM"),
)
CONFIGURATIONS = (
    ("anterior", "benign", "Anterior / benign"),
    ("anterior", "malignant", "Anterior / malignant"),
    ("posterior", "benign", "Posterior / benign"),
    ("posterior", "malignant", "Posterior / malignant"),
)
EXPECTED_TEST_CASES = 293
OUTPUT_DIRECTORY = WBBS_FILTERING / "pguq" / "test" / "analysis"


def _configure_matplotlib() -> None:
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError("Times New Roman is required for PGUQ figures.") from error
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


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected an object: {path}")
    return payload


def _load_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model, model_label in MODELS:
        root = WBBS_FILTERING / model / "pguq"
        performance_path = root / "test" / "analysis" / "performance_before_after.csv"
        inference_path = root / "test" / "analysis" / "analysis.json"
        if not performance_path.is_file() or not inference_path.is_file():
            raise RuntimeError(f"Missing verified PGUQ analysis for {model}.")
        with performance_path.open(encoding="utf-8", newline="") as handle:
            performance = list(csv.DictReader(handle))
        if len(performance) != len(CONFIGURATIONS) or any(int(row["case_count"]) != EXPECTED_TEST_CASES for row in performance):
            raise RuntimeError(f"Incomplete test performance table for {model}.")
        inference_payload = _read_json(inference_path)
        inference = {
            (str(row["view"]), str(row["lesion_target"])): row
            for row in inference_payload["inference"]
            if row["metric"] == "dice"
        }
        for row in performance:
            key = (row["view"], row["lesion_target"])
            dice = inference.get(key)
            if dice is None:
                raise RuntimeError(f"Missing Dice inference for {model}: {key}")
            rows.append(
                {
                    "model": model,
                    "model_label": model_label,
                    "view": row["view"],
                    "lesion_target": row["lesion_target"],
                    "label": f"{model_label}: {row['view'][0].upper()} / {row['lesion_target']}",
                    "case_count": int(row["case_count"]),
                    **{key: float(row[key]) for key in row if key not in {"view", "lesion_target", "case_count"}},
                    "dice_change": float(dice["mean_change"]),
                    "dice_ci_low": float(dice["bootstrap_ci_low"]),
                    "dice_ci_high": float(dice["bootstrap_ci_high"]),
                    "dice_fdr_q": float(dice["permutation_p_value_fdr_bh"]),
                }
            )
    return rows


def _write_tables(rows: list[dict[str, object]]) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIRECTORY / "pguq_test_performance_before_after.csv"
    columns = (
        "model_label", "view", "lesion_target", "case_count",
        "dice_before", "dice_after", "sensitivity_before", "sensitivity_after",
        "specificity_before", "specificity_after",
        "false_positives_per_case_before", "false_positives_per_case_after",
        "candidate_pixels", "kept_pixels", "removed_pixels",
        "dice_change", "dice_ci_low", "dice_ci_high", "dice_fdr_q",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)

    lines = [
        "# PGUQ held-out test performance",
        "",
        "All 293 held-out cases per configuration. Scores were calibrated from the corresponding validation split; no test-label tuning.",
        "",
        "| Model | View / target | Dice | Sensitivity | Specificity | False positives / case | Pixels removed | Dice FDR q |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in rows:
        removed_fraction = 100.0 * row["removed_pixels"] / row["candidate_pixels"] if row["candidate_pixels"] else 0.0
        lines.append(
            f"| {row['model_label']} | {row['view']} / {row['lesion_target']} | "
            f"{row['dice_before']:.4f} -> {row['dice_after']:.4f} | "
            f"{row['sensitivity_before']:.4f} -> {row['sensitivity_after']:.4f} | "
            f"{row['specificity_before']:.6f} -> {row['specificity_after']:.6f} | "
            f"{row['false_positives_per_case_before']:.3f} -> {row['false_positives_per_case_after']:.3f} | "
            f"{removed_fraction:.1f}% | {row['dice_fdr_q']:.4f} |"
        )
    (OUTPUT_DIRECTORY / "pguq_test_performance_before_after.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_performance(rows: list[dict[str, object]]) -> None:
    baseline = "#262626"
    filtered = plt.get_cmap("viridis")(0.60)
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    x = np.arange(len(rows))
    width = 0.36
    labels = [row["label"] for row in rows]
    for axis, metric, ylabel, upper in (
        (axes[0], "dice", "Macro Dice", 1.0),
        (axes[1], "false_positives_per_case", "False-positive regions per case", 1.0),
    ):
        before = np.asarray([row[f"{metric}_before"] for row in rows])
        after = np.asarray([row[f"{metric}_after"] for row in rows])
        axis.bar(x - width / 2, before, width, color=baseline, label="Baseline")
        axis.bar(x + width / 2, after, width, color=filtered, label="After PGUQ")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0.0, upper)
        axis.set_xticks(x, labels, rotation=38, ha="right")
        axis.grid(axis="y", color="#D0D0D0", linewidth=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    figure.savefig(OUTPUT_DIRECTORY / "pguq_test_performance.png", bbox_inches="tight")
    plt.close(figure)


def _plot_dice_effects(rows: list[dict[str, object]]) -> None:
    viridis = plt.get_cmap("viridis")
    changes = np.asarray([row["dice_change"] for row in rows])
    lower = np.asarray([row["dice_ci_low"] for row in rows])
    upper = np.asarray([row["dice_ci_high"] for row in rows])
    q_values = np.asarray([row["dice_fdr_q"] for row in rows])
    colors = [viridis(0.72) if q < 0.05 else viridis(0.33) for q in q_values]
    y = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(8.6, 5.4), constrained_layout=True)
    axis.errorbar(changes, y, xerr=np.vstack((changes - lower, upper - changes)), fmt="none", ecolor="#262626", capsize=3, linewidth=1, zorder=1)
    axis.scatter(changes, y, color=colors, s=42, zorder=2)
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(y, [row["label"] for row in rows])
    axis.invert_yaxis()
    axis.set_xlabel("Paired mean Dice change (after - before)")
    axis.set_xlim(-0.01, 0.04)
    axis.grid(axis="x", color="#D0D0D0", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for position, q_value in zip(y, q_values, strict=True):
        axis.text(0.039, position, f"q={q_value:.3f}", ha="right", va="center")
    figure.savefig(OUTPUT_DIRECTORY / "pguq_test_dice_effects.png", bbox_inches="tight")
    plt.close(figure)


def _plot_pixel_retention(rows: list[dict[str, object]]) -> None:
    baseline = "#262626"
    removed = plt.get_cmap("viridis")(0.60)
    fractions = np.asarray([100.0 * row["removed_pixels"] / row["candidate_pixels"] if row["candidate_pixels"] else 0.0 for row in rows])
    figure, axis = plt.subplots(figsize=(10.4, 4.8), constrained_layout=True)
    bars = axis.bar(np.arange(len(rows)), fractions, color=removed)
    axis.set_ylim(0.0, 100.0)
    axis.set_ylabel("Predicted lesion pixels removed (%)")
    axis.set_xticks(np.arange(len(rows)), [row["label"] for row in rows], rotation=38, ha="right")
    axis.grid(axis="y", color="#D0D0D0", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for bar, value in zip(bars, fractions, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1.8, f"{value:.1f}", ha="center", va="bottom")
    figure.savefig(OUTPUT_DIRECTORY / "pguq_test_pixel_removal.png", bbox_inches="tight")
    plt.close(figure)


def _plot_score_distribution(rows: list[dict[str, object]]) -> None:
    """Stream every complete test map; keep only scored-pixel values in memory."""
    true_positive_scores: list[np.ndarray] = []
    false_positive_scores: list[np.ndarray] = []
    map_paths: list[tuple[Path, float]] = []
    for row in rows:
        calibration = _read_json(
            WBBS_FILTERING / row["model"] / "pguq" / "val" / row["view"] / row["lesion_target"] / "calibration.json"
        )
        reference_p95 = float(calibration["reference_p95"])
        if not np.isfinite(reference_p95) or reference_p95 <= 0.0:
            raise RuntimeError(f"Invalid PGUQ reference P95 for {row['label']}")
        cases = WBBS_FILTERING / row["model"] / "pguq" / "test" / row["view"] / row["lesion_target"] / "cases"
        map_paths.extend((path, reference_p95) for path in sorted(cases.glob("*.pt")))

    for path, reference_p95 in tqdm(map_paths, desc="PGUQ score distribution", unit="map"):
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            record = PixelMapCaseRecord.from_payload(payload)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Invalid complete PGUQ map: {path}") from error
        record.pixel_scores.require_complete("PGUQ score-distribution analysis")
        scores = record.pixel_scores.scores[record.scored_mask].numpy() / reference_p95
        overlap = record.ground_truth_mask[record.scored_mask].numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError(f"Non-finite PGUQ score in {path}")
        if overlap.any():
            true_positive_scores.append(scores[overlap])
        if (~overlap).any():
            false_positive_scores.append(scores[~overlap])

    tp = np.concatenate(true_positive_scores) if true_positive_scores else np.empty(0, dtype=np.float32)
    fp = np.concatenate(false_positive_scores) if false_positive_scores else np.empty(0, dtype=np.float32)
    if not len(tp) or not len(fp):
        raise RuntimeError("PGUQ score-distribution analysis requires both overlap and false-positive pixels.")
    displayed_maximum = 3.0
    combined = np.concatenate((tp, fp))
    clipped_fraction = 100.0 * float(np.mean(combined > displayed_maximum))
    bins = np.linspace(0.0, displayed_maximum, 33)
    baseline = "#262626"
    false_positive = plt.get_cmap("viridis")(0.70)
    figure, axis = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    axis.hist(tp, bins=bins, color=baseline, alpha=0.72, label=f"Overlaps ground truth (n = {len(tp):,})")
    axis.hist(fp, bins=bins, color=false_positive, alpha=0.78, label=f"False-positive pixel (n = {len(fp):,})")
    axis.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Frozen validation threshold = 1.0")
    axis.set_xlim(0.0, displayed_maximum)
    axis.set_yscale("log")
    axis.set_xlabel("PGUQ score / validation reference P95")
    axis.set_ylabel("Predicted lesion pixels (log scale)")
    axis.grid(axis="y", color="#D0D0D0", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.legend(frameon=False)
    axis.text(0.99, 0.02, f"Scores > {displayed_maximum:.1f}: {clipped_fraction:.2f}% (not shown)", transform=axis.transAxes, ha="right", va="bottom")
    figure.savefig(OUTPUT_DIRECTORY / "pguq_test_score_distribution.png", bbox_inches="tight")
    plt.close(figure)


def _verify_complete_pixel_maps(rows: list[dict[str, object]]) -> None:
    """Fail closed before reporting figures as full test-set PGUQ evidence."""
    for row in rows:
        cases = WBBS_FILTERING / row["model"] / "pguq" / "test" / row["view"] / row["lesion_target"] / "cases"
        paths = sorted(cases.glob("*.pt"))
        if len(paths) != EXPECTED_TEST_CASES:
            raise RuntimeError(f"Expected {EXPECTED_TEST_CASES} complete PGUQ maps, found {len(paths)}: {cases}")
        # A single structural read per configuration verifies persisted map safety
        # without reloading the 4.3 GB test corpus solely for plotting.
        payload = torch.load(paths[0], map_location="cpu", weights_only=False)
        record = PixelMapCaseRecord.from_payload(payload)
        if not record.pixel_scores.is_complete:
            raise RuntimeError(f"Incomplete PGUQ map in completed test output: {paths[0]}")


def main() -> None:
    _configure_matplotlib()
    rows = _load_rows()
    _verify_complete_pixel_maps(rows)
    _write_tables(rows)
    _plot_performance(rows)
    _plot_dice_effects(rows)
    _plot_pixel_retention(rows)
    _plot_score_distribution(rows)
    (OUTPUT_DIRECTORY / "manifest.json").write_text(
        json.dumps(
            {
                "models": [model for model, _ in MODELS],
                "split": "test",
                "cases_per_configuration": EXPECTED_TEST_CASES,
                "font": "Times New Roman",
                "palette": "black/white with viridis emphasis",
                "figures": ["pguq_test_performance.png", "pguq_test_dice_effects.png", "pguq_test_pixel_removal.png", "pguq_test_score_distribution.png"],
                "safety": "Complete maps and complete held-out summaries only.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
