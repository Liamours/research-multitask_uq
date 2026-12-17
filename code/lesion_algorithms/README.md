# wbbs-lesion repo

This repo implements modular bounding-box-to-mask segmentation algorithms.

## Current scaffold

- `configs/examples/`: YAML run configs
- `scripts/run_from_config.py`: runnable entrypoint
- `src/algorithms/`: algorithm registry and thresholding methods
- `src/datasets/`: BS80K bbox and XML dataset adapters
- `src/io/`: mask placement and writing
- `src/logs/`: logger creation
- `src/metadata/`: run metadata writing
- `src/pipeline/`: run orchestration, postprocess, validation

## Run

```powershell
cd repositories/experiments/code/lesion_algorithms
python scripts\run_from_config.py --config configs\examples\bs80k_otsu_morph.yaml
```

Example configs:

- `configs/examples/bs80k_otsu_morph.yaml` writes anterior masks to `datasets/source/bs80k/labels/whole_body-lesion-segmentation\anterior`
- `configs/examples/bs80k_otsu_morph_posterior.yaml` writes posterior masks to `datasets/source/bs80k/labels/whole_body-lesion-segmentation\posterior`

Current BS80K path contract:

- Anterior images: `datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyANT`
- Posterior images: `datasets/source/bs80k/data/whole_body-raster-raw\wholeBodyPOST`
- Anterior XML bbox: `datasets/source/bs80k/labels/whole_body-lesion-bb\ant`
- Posterior XML bbox: `datasets/source/bs80k/labels/whole_body-lesion-bb\post`

Replace `python` with the preferred environment runner for the machine when needed.
