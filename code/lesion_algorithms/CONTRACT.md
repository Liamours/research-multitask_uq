# Repo Contract

## Goal

This repository implements modular bounding-box-to-mask segmentation algorithms, with BS80K as the guaranteed supported dataset.

## Required Repo Structure

- `configs/`: YAML run configs.
- `scripts/`: runnable entry scripts.
- `src/`: implementation code.
- `src/logs/`: logging code.
- `logs/`: emitted log files.
- `metadata/`: emitted run metadata files.

## Config Contract

Run configuration format is YAML.

Each runnable config should define:

- `run_name`
- `dataset.name`
- `dataset.input_root`
- `dataset.annotation_root`
- `dataset.output_root`
- `dataset.image_mode`
- `dataset.mask_mode`
- `algorithm.name`
- `algorithm.params`
- `output.color_map`
- `logging.level`
- `logging.save_dir`
- `metadata.save_dir`

Minimum intent:

- input location and type
- annotation location and type
- output location and mask format
- selected algorithm and parameters
- log destination
- metadata destination

## Logging Contract

Every run must emit logs with timestamps.

Logs should record:

- run start and end
- resolved config path
- selected dataset and algorithm
- input and output roots
- per-image progress when appropriate
- warnings and failures
- final summary counts

## Metadata Contract

Every run must emit structured metadata into `metadata/`.

Default metadata format:
- `json`

Each metadata record should capture:

- run name
- timestamp
- config path
- resolved config content or reference
- dataset identity
- algorithm identity
- output target
- run status
- aggregate counts
- error summary if any

## Output Contract

- Output is mask-only.
- Output mask dimensions must match input image dimensions.
- A single image may contain zero or more input bounding boxes.
- The target behavior is one connected component per bounding box.
- Output coloring is controlled by config.

## Design Rules

- Keep modules small and single-purpose.
- Avoid speculative abstractions.
- Add only the extension points needed by the current algorithms.
- BS80K support must stay first-class in every core path.
