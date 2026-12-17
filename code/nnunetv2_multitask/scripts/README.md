# Operational Scripts

Scripts are grouped by purpose. Run PowerShell helpers from the repository root with `uv` available; data, checkpoints, logs, and evaluation outputs are stored outside this repository.

- `analysis/`: parameter and FLOP benchmarking.
- `evaluation/`: best/latest checkpoint evaluation and six-experiment result tables.
- `inference/`: standalone multitask inference without the nnU-Net prediction CLI.
- `planning/`: canonical plan aliases for controlled ablations.
- `preprocessing/`: standalone paired-view preprocessing.
- `training/`: A1 setup, smoke tests, and sequential CBAM training launchers.
- `visualization/`: palette overlays for multitask predictions.

Use `training/setup_a1_lesion_only.ps1` to validate the A1 data setup, `training/run_ablation_smoke_tests.ps1` for short training checks, and the named scripts under `evaluation/` for completed-run evaluation. Before any comparison, follow the controlled-ablation policy maintained with the project context.

Bash versions of every PowerShell script sit next to the `.ps1` files (same name, `.sh`). They find `dataset_paths.sh` and `nnunet_runs.sh` upward from their own folder. `train_ablation_sequence.sh --epochs 100|50` and `evaluation/evaluate_best_latest.sh --model a1|a2|a3` hold the shared logic of the `_100epochs`/`_50epochs` and `evaluate_a*_best_latest` wrappers. Training and evaluation are heavy: run them on the GPU machine the project owner allows.
