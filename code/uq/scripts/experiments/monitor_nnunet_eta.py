"""Live ETA monitor for nnU-Net training.

nnUNetTrainer has no live ETA anywhere in its training loop, only a post-hoc per-epoch
"Epoch time: Xs" log line written after each epoch finishes. This tails that log instead of
touching nnU-Net's own trainer code, and writes a small eta.json next to the checkpoints so
another process or agent can read current progress without parsing the raw log itself.

Usage:
    uv run python scripts/experiments/monitor_nnunet_eta.py <fold_0 output folder> --total-epochs 100
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

EPOCH_RE = re.compile(r"Epoch (\d+)\s*$")
EPOCH_TIME_RE = re.compile(r"Epoch time: ([\d.]+) s")


def find_logs(output_folder: Path) -> list[Path]:
    """All training_log_*.txt files, oldest first.

    nnU-Net starts a new timestamped log file on every `--c` resume rather than appending to the
    original, so a run's full epoch history is spread across however many times it was paused.
    Reading only the newest file under-counts progress after any resume.
    """
    logs = sorted(output_folder.glob("training_log_*.txt"))
    if not logs:
        raise FileNotFoundError(f"No training_log_*.txt in {output_folder}")
    return logs


def human_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def parse_progress(log_text: str, total_epochs: int, window: int = 5) -> dict:
    current_epoch = None
    epoch_times = []
    for line in log_text.splitlines():
        time_match = EPOCH_TIME_RE.search(line)
        if time_match:
            epoch_times.append(float(time_match.group(1)))
            continue
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))

    recent = epoch_times[-window:]
    avg = sum(recent) / len(recent) if recent else None
    completed = len(epoch_times)
    remaining = max(total_epochs - completed, 0)
    eta_seconds = avg * remaining if avg is not None else None

    return {
        "current_epoch": current_epoch,
        "completed_epochs": completed,
        "total_epochs": total_epochs,
        "avg_epoch_time_s": round(avg, 2) if avg is not None else None,
        "remaining_epochs": remaining,
        "eta_seconds": round(eta_seconds, 1) if eta_seconds is not None else None,
        "eta_human": human_duration(eta_seconds) if eta_seconds is not None else None,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_folder", type=Path, help="nnU-Net fold_0 output folder to watch")
    parser.add_argument("--total-epochs", type=int, default=100)
    parser.add_argument("--interval", type=float, default=15.0, help="seconds between checks")
    parser.add_argument("--once", action="store_true", help="check once and exit, don't loop")
    args = parser.parse_args()

    eta_path = args.output_folder / "eta.json"
    while True:
        try:
            log_paths = find_logs(args.output_folder)
            log_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in log_paths)
            progress = parse_progress(log_text, args.total_epochs)
            eta_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(
                f"epoch {progress['completed_epochs']}/{progress['total_epochs']}  "
                f"avg {progress['avg_epoch_time_s']}s/epoch  ETA {progress['eta_human']}"
            )
        except FileNotFoundError as exc:
            print(f"waiting: {exc}")
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
