"""Paired significance test between SegFormer and nnU-Net lesion segmentation.

Both sides must be scored by `nnunetv2.evaluation.evaluate_multitask_predictions`,
which writes per-case/per-view/per-label rows under `tasks.<task>.per_case_view_label`.
Rows are paired on (case_id, view, label_name), so the two models are compared on
identical cases with identical ground truth.
"""

import argparse
import json
from pathlib import Path

import numpy as np


from wbbs_lguq.evaluation.significance import benjamini_hochberg, wilcoxon_signed_rank_p_value
from wbbs_lguq import runlog

log = runlog.configure(__file__)

METRICS = ("dice", "sensitivity", "specificity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", nargs="+", required=True,
                        help="Comparisons as 'label_a=metrics_a.json|label_b=metrics_b.json' "
                             "(pipe separator, since Windows paths contain colons)")
    parser.add_argument("--task", default="lesion")
    parser.add_argument("--output", required=True, help="Output directory for the JSON and Markdown report.")
    return parser.parse_args()


def _rows(metrics_file: Path, task: str) -> dict[tuple[str, str, str], dict]:
    payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    return {
        (row["case_id"], row["view"], row["label_name"]): row
        for row in payload["tasks"][task]["per_case_view_label"]
    }


def _compare(label_a: str, rows_a: dict, label_b: str, rows_b: dict) -> list[dict]:
    shared = sorted(set(rows_a) & set(rows_b))
    if not shared:
        raise ValueError(f"No shared (case, view, label) rows between {label_a} and {label_b}.")
    results = []
    for view in sorted({key[1] for key in shared}):
        for label_name in sorted({key[2] for key in shared}):
            keys = [key for key in shared if key[1] == view and key[2] == label_name]
            for metric in METRICS:
                paired = [
                    (rows_a[key][metric], rows_b[key][metric])
                    for key in keys
                    if rows_a[key][metric] is not None and rows_b[key][metric] is not None
                ]
                if len(paired) < 2:
                    continue
                values_a = np.asarray([value for value, _ in paired], dtype=np.float64)
                values_b = np.asarray([value for _, value in paired], dtype=np.float64)
                results.append({
                    "view": view,
                    "label": label_name,
                    "metric": metric,
                    "model_a": label_a,
                    "model_b": label_b,
                    "n": len(paired),
                    "mean_a": float(values_a.mean()),
                    "mean_b": float(values_b.mean()),
                    "mean_difference": float((values_b - values_a).mean()),
                    "wilcoxon_p_value": wilcoxon_signed_rank_p_value(values_a, values_b),
                })
    return results


def _markdown(all_rows: list[dict], task: str) -> str:
    lines = [
        f"# SegFormer vs nnU-Net paired significance ({task} task, test split)",
        "",
        "Paired Wilcoxon signed-rank on per-case, per-view scores from the same evaluator.",
        "Benjamini-Hochberg FDR correction is applied across every row in this table.",
        "",
        "| View | Label | Metric | A | B | Mean A | Mean B | Mean B-A | Raw p | FDR p | n |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in all_rows:
        lines.append(
            f"| {row['view']} | {row['label']} | {row['metric']} | {row['model_a']} | {row['model_b']} | "
            f"{row['mean_a']:.4f} | {row['mean_b']:.4f} | {row['mean_difference']:+.4f} | "
            f"{row['wilcoxon_p_value']:.4f} | {row['wilcoxon_p_value_fdr_bh']:.4f} | {row['n']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    all_rows: list[dict] = []
    for pair in args.pairs:
        left, right = pair.split("|")
        label_a, file_a = left.split("=", 1)
        label_b, file_b = right.split("=", 1)
        all_rows.extend(
            _compare(label_a, _rows(Path(file_a), args.task), label_b, _rows(Path(file_b), args.task))
        )

    adjusted = benjamini_hochberg(np.asarray([row["wilcoxon_p_value"] for row in all_rows], dtype=np.float64))
    for row, value in zip(all_rows, adjusted, strict=True):
        row["wilcoxon_p_value_fdr_bh"] = float(value)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "segformer_nnunet_significance.json").write_text(
        json.dumps({"task": args.task, "rows": all_rows}, indent=2), encoding="utf-8"
    )
    report = _markdown(all_rows, args.task)
    (output_dir / "segformer_nnunet_significance.md").write_text(report, encoding="utf-8")
    log.info(report)


if __name__ == "__main__":
    main()
