"""Read-only progress for the two SOTA baselines. Use --tag smoke for smoke runs."""
import argparse
import shutil
import subprocess

from cv_common import ROOT, load_spec, run_id
from run_queue import active_jobs, complete, output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    spec = load_spec(args.tag)
    jobs = active_jobs(spec)
    done = [job for job in jobs if complete(spec, job, {})]
    print(f"{len(done)} of {len(jobs)} jobs trained and evaluated")
    for job in jobs:
        folder = output_dir(spec, job[0])
        if job in done:
            status = "done"
        elif (folder / "last.pt").is_file():
            status = "checkpoint available"
        else:
            status = "pending"
        print(f"{run_id(*job)} {status}")
    print(f"free disk {shutil.disk_usage(ROOT).free / 2**30:.1f} GB")
    try:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print(f"GPU memory {used}")
    except (OSError, subprocess.CalledProcessError):
        print("nvidia-smi not found")


if __name__ == "__main__":
    main()
