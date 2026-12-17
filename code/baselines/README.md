# baselines-bs80k

Re-implementations of published bone-scan segmentation architectures, trained and evaluated on the same BS-80K cases, split and masks as the MAUF-Net paper. Plan and protocol: `wiki/notes/camera_ready_experiments-141126.md` in the project root.

| Folder | Holds |
|---|---|
| `configs/` | one JSON per baseline: paths, model, hyperparameters from the original code, seed |
| `src/bs80k_baselines/` | `data.py` (split from the Zenodo manifest, views, masks), `metrics.py` (lesion-bearing Dice of Table III), `losses.py`, `models.py` (wrappers around the released code), `train.py`, `evaluate.py` |
| `tests/` | smoke tests |

The released code of Bone-Segnet (`repositories/bone-segnet`) is imported at run time and not copied, because the repository lacks a license file.

For the [two-epoch comparison](../../results/baselines/mauf_split-2epochs-261212/README.md), use direct training without a fold. The [full SOTA queue](../cv_runs-bs80k/README.md) uses fold 0 and remains paused.

## Post-training uncertainty evaluation

See the [UQ results](../../results/uncertainty_quantification/mauf_split-100epochs-261213/README.md). For each model, provide its 100-epoch run directory with the verified best checkpoint and the original source data. From the project root set `RUN` to the run directory and use the original output layout in a fresh workspace.

```bash
export PYTHONPATH="$PWD/repositories/experiments/code/baselines/src:$PWD/repositories/experiments/code/uq/src"
python -m bs80k_baselines.uq_records "$RUN" results/uncertainty_quantification/mauf_split-100epochs-261213
# After extracting both models
python -m bs80k_baselines.uq_comparison
```
