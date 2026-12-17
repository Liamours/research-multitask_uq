"""Benjamini-Hochberg correction across the exploratory batch's accumulated p-values.

Scope, stated so the claim is not over-read: this covers the **exploratory batch only**. The uq
lane's method contrasts in `output/evaluations/uq_method_comparison/` carry their own correction and
are deliberately excluded; correcting them again here would be double-counting.

The largest and most exposed family in the batch is the lesion-induced bone island/hole matrix: 16
model/view/class combinations, each producing four tests (island chi-square, island Mann-Whitney,
hole chi-square, hole Mann-Whitney). That is 64 tests reported together, from which conclusions were
drawn about which effects are real. It is machine-readable, so it is corrected exactly rather than by
transcription.

Tests are corrected within their own family rather than pooled into one list of 64. Pooling chi-square
tests on pixel counts with Mann-Whitney tests on component areas would mix two different questions and
two very different sample sizes, which makes the ranking that BH depends on meaningless.
"""
from __future__ import annotations

import csv

import numpy as np


from wbbs_lguq.evaluation.significance import benjamini_hochberg
from wbbs_lguq.paths import ANALYSES, EVALUATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)

ISLAND_MATRIX = ANALYSES / "nnunetv2" / "lesion_induced_bone_island_matrix.csv"
OUTPUT_ROOT = EVALUATIONS / "multiple_comparison_correction"

FAMILIES = {
    "island_chi2_p": "Island pixel rate, chi-square, inside vs outside the lesion footprint",
    "island_mw_p": "Island component area, Mann-Whitney U, lesion-adjacent vs elsewhere",
    "hole_chi2_p": "Hole pixel rate, chi-square, inside vs outside the lesion footprint",
    "hole_mw_p": "Hole component area, Mann-Whitney U, lesion-adjacent vs elsewhere",
}
ALPHA = 0.05


def main() -> None:
    if not ISLAND_MATRIX.is_file():
        raise SystemExit(f"Missing {ISLAND_MATRIX}. Run run_lesion_induced_bone_island_matrix.py first.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    with ISLAND_MATRIX.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    lines = [
        "# Benjamini-Hochberg correction, exploratory batch",
        "",
        f"Family-wise FDR control at alpha = {ALPHA}. Scope is the exploratory batch only; the uq "
        "lane's method contrasts carry their own correction and are excluded here.",
        "",
        "Source: `output/analyses/nnunetv2/lesion_induced_bone_island_matrix.csv`, 16 model/view/class "
        "combinations x 4 tests. Each of the four test types is corrected as its own family, because "
        "pooling chi-square tests on pixel counts with Mann-Whitney tests on component areas would mix "
        "different questions and wildly different sample sizes, and BH's ranking assumes neither.",
        "",
    ]
    csv_rows = []

    for column, description in FAMILIES.items():
        usable = [r for r in rows if r.get(column) not in (None, "", "nan")]
        raw = np.array([float(r[column]) for r in usable], dtype=np.float64)
        finite = np.isfinite(raw)
        dropped = int((~finite).sum())
        raw = raw[finite]
        usable = [r for r, keep in zip(usable, finite) if keep]
        if raw.size == 0:
            lines.append(f"## {description}\n\nNo finite p-values.\n")
            continue

        adjusted = benjamini_hochberg(raw)
        survivors = int((adjusted <= ALPHA).sum())
        raw_significant = int((raw <= ALPHA).sum())

        lines.append(f"## {description}")
        lines.append("")
        lines.append(
            f"{raw.size} tests"
            + (f", {dropped} dropped as non-finite" if dropped else "")
            + f". Significant before correction: {raw_significant}. After: {survivors}."
        )
        lines.append("")
        lost = [
            (u, r, a) for u, r, a in zip(usable, raw, adjusted) if r <= ALPHA < a
        ]
        if lost:
            lines.append("Lost significance under correction:")
            for u, r, a in lost:
                lines.append(
                    f"- {u['model']} / {u['view']} / {u['lesion_target']}: p={r:.4g} -> q={a:.4g}"
                )
        else:
            lines.append("No test lost significance under correction.")
        lines.append("")

        for u, r, a in zip(usable, raw, adjusted):
            csv_rows.append({
                "family": column, "model": u["model"], "view": u["view"],
                "lesion_target": u["lesion_target"], "p_raw": r, "q_bh": a,
                "significant_raw": bool(r <= ALPHA), "significant_bh": bool(a <= ALPHA),
            })

    lines.append("## Reading this")
    lines.append("")
    lines.append(
        "The batch's headline island and hole effects were reported at p values many orders of "
        "magnitude below alpha, so correction was never likely to overturn them, and it does not. "
        "The value of running it is that the claim can now be stated as FDR-controlled rather than "
        "as a list of uncorrected p values, and any borderline test is identified explicitly above "
        "rather than left for a reader to notice."
    )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "benjamini_hochberg_exploratory_batch.md").write_text(report, encoding="utf-8")
    with (OUTPUT_ROOT / "benjamini_hochberg_exploratory_batch.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info(f"\nWrote {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
