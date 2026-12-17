"""Feature embeddings and LGUQ coverage curves for all nine models.

Sections 2 and 8.4 of `exploratory-uq-analyses.md` produced these for the flagship nnU-Net
multi-task-head model only. This extends them to every model and every view/class combination.

No GPU inference. The uq lane's method sweep already stored, per predicted region, a pooled decoder
feature vector (`mean_feature`), the LGUQ score, the region area, and the ground-truth overlap, in
`output/wbbs_filtering/<model>/methods/<split>/<view>/<target>/records.jsonl`. Everything here reads
those. Recomputing would mean a forward and backward pass per region for numbers that already exist
and were verified against the stored LGUQ records at a maximum relative difference of 0.

Two things to know when reading the output.

**Feature dimensionality differs by backend**, 32 for nnU-Net and 256 for SegFormer, because their
decoders carry different channel counts. Each model is embedded in its own space, so embeddings are
never pooled across models and the axes of one panel mean nothing in another. Only the structure
within a panel is interpretable.

**Normalization follows the established filtering protocol**: each LGUQ score is divided by the 95th
percentile of that same configuration's *validation true-positive* region scores, matching
`context/uq/baseline-comparison-results.md`. The frozen operating threshold of 1.0 is drawn on every
coverage curve.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wbbs_lguq.viz.figure_style import MODEL_ORDER, PROSE_NAMES, apply_house_style, model_style, new_figure
from wbbs_lguq.paths import VISUALIZATIONS
from wbbs_lguq.viz.records import load_regions, reference_p95
from wbbs_lguq import runlog

log = runlog.configure(__file__)

# Superseded: run_manuscript_figures.py is the producer of these subjects and builds them at their
# placed width. This script writes full-width versions, so its output is a working artefact and
# goes under output/visualizations/, never into output/figures/.
OUTPUT_ROOT = VISUALIZATIONS / "figure_drafts"
VIEWS = ("anterior", "posterior")
LESION_CLASSES = ("benign", "malignant")
THRESHOLDS = np.linspace(0.0, 2.0, 41)


def coverage_figures() -> list[Path]:
    written = []
    for view in VIEWS:
        for lesion_class in LESION_CLASSES:
            figure, axis = new_figure(width_in=5.6, height_in=4.2)
            drawn = 0
            for backend, model_name in MODEL_ORDER:
                test = load_regions(model_name, "test", view, lesion_class)
                p95 = reference_p95(model_name, view, lesion_class)
                if test is None or p95 is None or p95 <= 0:
                    continue
                normalized = test["scores"] / p95
                precision = []
                for threshold in THRESHOLDS:
                    kept = normalized <= threshold
                    precision.append(test["is_true_positive"][kept].mean() if kept.any() else np.nan)
                style = model_style(backend, model_name)
                axis.plot(THRESHOLDS, precision, color=style.color, linestyle=style.linestyle,
                          linewidth=1.4, label=f"{style.label} (n={test['scores'].size})")
                drawn += 1
            if drawn == 0:
                plt.close(figure)
                continue
            axis.axvline(1.0, color="0.35", linestyle=":", linewidth=1.2)
            axis.annotate("frozen threshold", xy=(1.0, 0.02), xytext=(1.05, 0.02),
                          fontsize=7, color="0.35")
            axis.set_xlabel("LGUQ threshold, score divided by validation true-positive P95")
            axis.set_ylabel("share of retained regions that are true positive")
            axis.set_title(f"Coverage by LGUQ threshold\n{view}, {lesion_class}, test split")
            axis.legend(loc="lower left", fontsize=6)
            destination = OUTPUT_ROOT / f"coverage_{view}_{lesion_class}.png"
            figure.savefig(destination)
            plt.close(figure)
            log.info(f"  {destination.name}, {drawn} models")
            written.append(destination)
    return written


def embedding_figure(backend: str, model_name: str) -> Path | None:
    from sklearn.manifold import TSNE
    import umap

    panels = [(v, c) for v in VIEWS for c in LESION_CLASSES]
    loaded = {(v, c): load_regions(model_name, "test", v, c) for v, c in panels}
    p95 = {(v, c): reference_p95(model_name, v, c) for v, c in panels}
    usable = [k for k in panels if loaded[k] is not None and loaded[k]["scores"].size >= 12
              and p95[k] not in (None, 0)]
    if not usable:
        log.info(f"  {model_name}: no panel with enough regions, skipped")
        return None

    apply_house_style()
    figure, axes = plt.subplots(2, len(usable), figsize=(3.0 * len(usable), 6.0),
                                layout="constrained", squeeze=False)
    scatter = None
    for column, key in enumerate(usable):
        data = loaded[key]
        features = data["features"]
        normalized = data["scores"] / p95[key]
        count = features.shape[0]

        tsne = TSNE(n_components=2, perplexity=min(30, max(5, count - 1)), random_state=42, init="pca")
        reducer = umap.UMAP(n_components=2, n_neighbors=min(15, max(2, count - 1)), random_state=42)
        coordinates = [tsne.fit_transform(features), reducer.fit_transform(features)]

        for row, (coords, label) in enumerate(zip(coordinates, ("t-SNE", "UMAP"))):
            axis = axes[row][column]
            scatter = axis.scatter(coords[:, 0], coords[:, 1], c=normalized, cmap="coolwarm",
                                   s=14, alpha=0.8, edgecolors="none", vmin=0, vmax=2)
            false_positive = ~data["is_true_positive"]
            axis.scatter(coords[false_positive, 0], coords[false_positive, 1], facecolors="none",
                         edgecolors="black", s=34, linewidths=0.5)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            if row == 0:
                axis.set_title(f"{key[0]}, {key[1]}\nn={count}, {int(false_positive.sum())} FP", fontsize=8)
            if column == 0:
                axis.set_ylabel(label)

    figure.colorbar(scatter, ax=axes, label="LGUQ score / validation true-positive P95", shrink=0.7)
    figure.suptitle(
        f"{PROSE_NAMES[(backend, model_name)]}: decoder region features, "
        f"coloured by LGUQ, black rings mark false positives", fontsize=9,
    )
    destination = OUTPUT_ROOT / f"embedding_{backend}_{model_name}.png"
    figure.savefig(destination)
    plt.close(figure)
    log.info(f"  {destination.name}, {len(usable)} panels")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-embeddings", action="store_true")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    log.info("coverage curves")
    written = coverage_figures()

    if not args.skip_embeddings:
        log.info("embeddings")
        for backend, model_name in MODEL_ORDER:
            result = embedding_figure(backend, model_name)
            if result:
                written.append(result)

    log.info(f"\nWrote {len(written)} figure(s) to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
