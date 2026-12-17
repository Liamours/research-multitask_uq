"""The statistics script on made-up runs: known effect, Holm order, folds and seeds are aggregated as the spec says.

    uv run --no-project --with pandas --with numpy --with scipy --with pytest pytest repositories/experiments/tests/cv_runs
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "cv_runs"))
import cv_common  # noqa: E402
import cv_statistics  # noqa: E402

SPEC = cv_common.load_spec()
SETTINGS = SPEC["statistics"]
SPLIT_PLAN = cv_common.load_split_plan(SPEC)


def make_run(root: Path, model: str, fold: int, seed: int, cases: list[str], gain: float, rng) -> None:
    folder = root / "runs" / f"{model}-fold_{fold}-seed_{seed}"
    folder.mkdir(parents=True)
    rows = [{"case": c, "view": v, "truth_pixels": 10, "dice_no_uq": 0.4 + gain + rng.normal(0, 0.05),
             "dice_metaseg": 0.45 + gain + rng.normal(0, 0.05)} for c in cases for v in ("anterior", "posterior")]
    pd.DataFrame(rows).to_csv(folder / "units_fold_test.csv", index=False)
    metrics = {"dice_no_uq": float(np.mean([r["dice_no_uq"] for r in rows])), "dice_metaseg": float(np.mean([r["dice_metaseg"] for r in rows]))}
    (folder / "summary.json").write_text(json.dumps({"model": model, "fold": fold, "seed": seed, "fold_test": metrics}), encoding="utf-8")


def test_known_gain_is_found_and_aggregated(tmp_path):
    rng = np.random.default_rng(0)
    all_cases = [f"bs80k_{i:04d}" for i in range(100)]
    for entry in SPLIT_PLAN["settings"]:
        fold, seed = entry["fold"], entry["training_seed"]
        cases = all_cases[fold * 20:(fold + 1) * 20]
        # Shift fold-0 seeds 43 and 44 to verify fold_table ignores them and seed_table uses fold 0 only.
        seed_shift = 0.25 if seed != 42 else 0.0
        make_run(tmp_path, "mauf_net", fold, seed, cases, 0.05 + seed_shift, rng)
        make_run(tmp_path, "baseline", fold, seed, cases, 0.0 + seed_shift, rng)
        make_run(tmp_path, "cbam_single", fold, seed, cases, 0.02 + seed_shift, rng)
    summary = cv_statistics.main(tmp_path, SETTINGS, split_plan=SPLIT_PLAN)
    assert summary["runs"] == 21 and summary["folds"] == [0, 1, 2, 3, 4] and summary["seeds"] == [42, 43, 44]
    tests = pd.read_csv(tmp_path / "statistics" / "paired_tests.csv")
    main_test = tests[tests.comparison == "MAUF-Net with MetaSeg against baseline"].iloc[0]
    assert main_test.cases == 100 and 0.08 < main_test.mean_difference < 0.12
    assert main_test.ci95_low < main_test.mean_difference < main_test.ci95_high and main_test.holm_p < 1e-6
    folds = pd.read_csv(tmp_path / "statistics" / "fold_table.csv")
    assert set(folds.model) == {"mauf_net", "baseline", "cbam_single"} and folds.dice_metaseg_std.notna().all()
    mauf_fold_mean = folds.loc[folds.model == "mauf_net", "dice_metaseg_mean"].iloc[0]
    assert 0.45 < mauf_fold_mean < 0.55  # fold-0 seeds 43 and 44 (+0.25 shift) must not contaminate five-fold mean
    seeds = pd.read_csv(tmp_path / "statistics" / "seed_table.csv")
    mauf_seed_mean = seeds.loc[seeds.model == "mauf_net", "dice_metaseg_mean"].iloc[0]
    assert mauf_seed_mean > 0.60  # fold-0 three-seed mean reflects the +0.25 shift on seeds 43 and 44


def test_table_builder_reads_the_statistics(tmp_path):
    rng = np.random.default_rng(1)
    cases = [f"bs80k_{i:04d}" for i in range(40)]
    for fold in range(5):
        for model, gain in (("mauf_net", 0.05), ("baseline", 0.0)):
            make_run(tmp_path, model, fold, 42, cases[fold * 8:(fold + 1) * 8], gain, rng)
    cv_statistics.main(tmp_path, SETTINGS)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "draft_writing" / "scripts"))
    import build_table_cv

    config = json.loads((Path(__file__).resolve().parents[3] / "draft_writing" / "configs" / "table_cv.json").read_text(encoding="utf-8"))
    config["paths"]["fold_table"] = str((tmp_path / "statistics" / "fold_table.csv"))
    rows, tex = build_table_cv.build(config, root=Path("/"))
    assert [r[0] for r in rows] == ["nnU-Net, single-task", "MAUF-Net without filtering", "MAUF-Net"]  # cbam_single has no runs, so no row
    assert "$\\pm$" in rows[2][1] and "\\begin{tabular}" in tex


def test_claims_report_pending_until_the_text_has_a_number(tmp_path):
    rng = np.random.default_rng(2)
    cases = [f"bs80k_{i:04d}" for i in range(40)]
    for fold in range(5):
        for model, gain in (("mauf_net", 0.05), ("baseline", 0.0)):
            make_run(tmp_path, model, fold, 42, cases[fold * 8:(fold + 1) * 8], gain, rng)
    cv_statistics.main(tmp_path, SETTINGS)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "draft_writing" / "scripts"))
    import verify_cv_numbers

    claims = json.loads(verify_cv_numbers.CLAIMS.read_text(encoding="utf-8"))
    rows = verify_cv_numbers.evaluate(claims, tmp_path / "statistics")
    status = {r[1]: r[4] for r in rows}
    assert status["MAUF-Net out-of-fold malignant Dice, mean over folds"] == "PENDING"
    assert status["MAUF-Net out-of-fold skeleton Dice on manual views"] == "MISSING"  # the made-up runs have no skeleton column
    claims[0]["expected"] = 0.0
    assert verify_cv_numbers.evaluate(claims, tmp_path / "statistics")[0][4] == "DIFFERENT"


def test_holm_is_monotone_and_capped():
    assert cv_statistics.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert cv_statistics.holm([0.9, 0.8]) == [1.0, 1.0]


def test_control_comparison_only_uses_shared_fold_seed_and_view():
    rows = []
    for part in ("fold_test", "holdout"):
        for case in ("case1", "case2"):
            for model, fold, seed, score in [("mauf_net", 0, 42, 0.8), ("cbam_continue", 0, 42, 0.6),
                                             ("mauf_net", 0, 43, 0.1), ("mauf_net", 1, 42, 0.1)]:
                rows.append(dict(model=model, part=part, case=case, view="anterior", fold=fold, seed=seed,
                                 dice_metaseg=score, dice_no_uq=score))
    tests = cv_statistics.paired_tests(pd.DataFrame(rows), SETTINGS)
    assert tests.cases.tolist() == [2, 2]
    np.testing.assert_allclose(tests.mean_difference, 0.2)
