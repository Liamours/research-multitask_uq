"""Cross-validation statistics of the camera-ready runs (spec `statistics`), from the per-unit tables of evaluate_run.py.

    uv run --no-project --with pandas --with numpy --with scipy python repositories/experiments/code/cv_runs/cv_statistics.py [--tag smoke]

Every setting (metrics, comparisons, bootstrap draws and seed, interval) is read from spec `statistics`. Writes <run_root>/statistics/: fold_table.csv (mean and SD over the five folds of every metric, per model and part), seed_table.csv (spread over
seeds), paired_tests.csv (case-level Wilcoxon signed-rank on the seed-averaged per-case malignant Dice, bootstrap 95% interval of the mean
difference, Holm-adjusted p) and summary.json. A case's Dice is the mean over its views that have a malignant hotspot.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_common import load_spec, load_split_plan, path_of, run_id  # noqa: E402


def comparison_pairs(split_plan: dict) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Return (five_fold_pairs, three_seed_pairs) as sets of (fold, seed) tuples from split_plan.json."""
    settings = split_plan["settings"]
    five_fold = {(s["fold"], s["training_seed"]) for s in settings if s["five_fold"]}
    three_seed = {(s["fold"], s["training_seed"]) for s in settings if s["three_seed"]}
    return five_fold, three_seed


def filter_pairs(frame: pd.DataFrame, pairs: set[tuple[int, int]] | None) -> pd.DataFrame:
    if pairs is None or frame.empty:
        return frame
    mask = [pair in pairs for pair in zip(frame["fold"], frame["seed"])]
    return frame.loc[mask]

def read_runs(run_root: Path, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for summary_file in sorted((run_root / "runs").glob("*/summary.json")):
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        for part in ("fold_test", "holdout"):
            if "error" in summary.get(part, {}) or part not in summary:
                continue
            rows.append({"model": summary["model"], "fold": summary["fold"], "seed": summary["seed"], "part": part,
                         **{k: v for k, v in summary[part].items() if k in metrics}})
    return pd.DataFrame(rows)


def read_units(run_root: Path) -> pd.DataFrame:
    frames = []
    for summary_file in sorted((run_root / "runs").glob("*/summary.json")):
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        for part in ("fold_test", "holdout"):
            table = summary_file.parent / f"units_{part}.csv"
            if table.is_file() and summary.get(part) and "error" not in summary[part]:
                frame = pd.read_csv(table)
                frame = frame[frame.truth_pixels > 0].assign(model=summary["model"], fold=summary["fold"], seed=summary["seed"], part=part)
                frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def paired_dice(units: pd.DataFrame, comparison: dict, part: str) -> pd.DataFrame:
    """Match the same observations first. The continued CBAM has just one fold and seed."""
    keys = ["case", "fold", "seed", "view"]
    sides = {}
    for side in ("a", "b"):
        mask = (units.model == comparison[side]) & (units.part == part)
        sides[side] = units.loc[mask].set_index(keys)[comparison[f"column_{side}"]]
        if not sides[side].index.is_unique:
            raise ValueError(f"Duplicate view in {comparison[side]} {part}")
    paired = pd.concat(sides, axis=1, join="inner").dropna()
    return paired.groupby(level=keys[:-1]).mean().groupby(level="case").mean()


def bootstrap_interval(difference: np.ndarray, draws: int, seed: int, percentiles: list[float]) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, len(difference), size=(draws, len(difference)))].mean(axis=1)
    return float(np.percentile(means, percentiles[0])), float(np.percentile(means, percentiles[1]))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def paired_tests(units: pd.DataFrame, settings: dict, allowed_pairs: set[tuple[int, int]] | None = None) -> pd.DataFrame:
    units = filter_pairs(units, allowed_pairs)
    rows = []
    for part in ("fold_test", "holdout"):
        for comparison in settings["comparisons"]:
            label = comparison["label"]
            paired = paired_dice(units, comparison, part)
            if len(paired) < 2:
                continue
            difference = (paired.a - paired.b).to_numpy()
            low, high = bootstrap_interval(difference, settings["bootstrap_draws"], settings["bootstrap_seed"], settings["interval_percentiles"])
            nonzero = difference[difference != 0]
            p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
            rows.append({"part": part, "comparison": label, "cases": len(paired), "mean_a": float(paired.a.mean()),
                         "mean_b": float(paired.b.mean()), "mean_difference": float(difference.mean()),
                         "ci95_low": low, "ci95_high": high, "wilcoxon_p": p})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["holm_p"] = holm(table.wilcoxon_p.tolist())
    return table


def fold_level(runs: pd.DataFrame, metrics: list[str],
               five_fold_pairs: set[tuple[int, int]] | None = None,
               three_seed_pairs: set[tuple[int, int]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    present = [m for m in metrics if m in runs]
    fold_runs = filter_pairs(runs, five_fold_pairs)
    per_fold = fold_runs.groupby(["model", "part", "fold"])[present].mean().reset_index()
    over_folds = per_fold.groupby(["model", "part"])[present].agg(["mean", "std"])
    over_folds.columns = [f"{m}_{s}" for m, s in over_folds.columns]
    seed_runs = filter_pairs(runs, three_seed_pairs)
    per_seed = seed_runs.groupby(["model", "part", "seed"])[present].mean().reset_index()
    over_seeds = per_seed.groupby(["model", "part"])[present].agg(["mean", "std"])
    over_seeds.columns = [f"{m}_{s}" for m, s in over_seeds.columns]
    return over_folds.reset_index(), over_seeds.reset_index()


def main(run_root: Path, settings: dict, split_plan: dict | None = None) -> dict:
    runs, units = read_runs(run_root, settings["metrics"]), read_units(run_root)
    if runs.empty:
        raise SystemExit(f"no finished runs under {run_root / 'runs'}")
    out = run_root / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    five_fold_pairs, three_seed_pairs = comparison_pairs(split_plan) if split_plan is not None else (None, None)
    folds, seeds = fold_level(runs, settings["metrics"], five_fold_pairs, three_seed_pairs)
    tests = paired_tests(units, settings, five_fold_pairs) if not units.empty else pd.DataFrame()
    folds.to_csv(out / "fold_table.csv", index=False)
    seeds.to_csv(out / "seed_table.csv", index=False)
    tests.to_csv(out / "paired_tests.csv", index=False)
    summary = {"runs": len(runs.drop_duplicates(["model", "fold", "seed"])), "models": sorted(runs.model.unique()), "folds": sorted(runs.fold.unique().tolist()),
               "seeds": sorted(runs.seed.unique().tolist()), "tests": tests.to_dict("records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(folds.to_string(index=False))
    print(tests.to_string(index=False) if not tests.empty else "no paired tests (a model is missing)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    arguments = parser.parse_args()
    specification = load_spec(arguments.tag)
    root = path_of(specification, "run_root")
    if not arguments.tag:
        from run_queue import job_order

        queue = specification["queue"]
        jobs = job_order(specification, queue["model_order"] + queue["control_models"],
                         range(specification["folds"]["n_folds"]), specification["seeds"])
        expected = {run_id(*job) for job in jobs}
        actual = {p.parent.name for p in (root / "runs").glob("*/summary.json")}
        if actual != expected:
            raise SystemExit(f"Expected {len(expected)} E2 and control results, missing {len(expected - actual)}, unexpected {len(actual - expected)}")
        for name in expected:
            folder = root / "runs" / name
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if summary.get("limit") or run_id(summary["model"], summary["fold"], summary["seed"]) != name:
                raise SystemExit(f"Unexpected run identity or case limit for {name}")
            for part in ("fold_test", "holdout"):
                if not summary.get(part) or "error" in summary[part] or not (folder / f"units_{part}.csv").is_file():
                    raise SystemExit(f"Incomplete results for {name} {part}")
    split_plan = load_split_plan(specification)
    main(root, specification["statistics"], split_plan=split_plan)
