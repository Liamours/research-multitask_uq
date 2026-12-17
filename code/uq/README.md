# Gradient-Based Uncertainty Quantification for WBBS

PyTorch library for post-hoc gradient-based uncertainty quantification on lesion segmentation
models: Local Gradients UQ (LGUQ, region-level) and Pixel-wise Gradient UQ (PGUQ, pixel-level),
sharing the same adapters, metrics, filtering, and visualization utilities.

## Current scope

- U-Net, U-Net + CBAM, and SegFormer adapter support
- Region-level LGUQ and pixel-wise PGUQ scoring
- Connected-region false-positive filtering
- Dice before/after filtering, sensitivity, specificity, and false-positive-region metrics
- Shared visualization and synthetic WBBS-style smoke tests

## LGUQ scoring

Each lesion candidate is a 4- or 8-connected predicted region. Its target is Schott et al.'s
selected-class region mean, `p_i log(p_i / (1/C))`, and its score is the L1 norm of gradients at
the selected model target. One model forward pass is shared by all regions in a scoring call; each
region still needs one vector-Jacobian product. Gradient scoring does not write to parameter
`.grad` and works when called inside `torch.inference_mode()`.

Scores are normalized by P95 from a finite, non-negative low-uncertainty reference pool for the
same trained model. Selecting that pool remains a validation-data decision. Filtering matches
scores to regions by `region_id`, removes values strictly above the threshold, and supports empty
predictions when their mask is supplied.

## PGUQ scoring

`PixelGradientsUQ` scores each selected prediction pixel by the L1 norm of the gradient of an
auxiliary cross-entropy loss with respect to a selected model stage. The default
`auxiliary_target="predicted"` uses the pixel's predicted one-hot label; `"uniform"` and
lesion-focused `"positive_class"` are also available.

One segmentation forward pass is shared by all selected pixels. Each pixel still needs one
vector-Jacobian product, so `max_pixels` is suitable for quick inspection only. Its unscored
pixels are zero and must not be used for region aggregation or filtering; use `score_full_map` for
those decisions. Call PGUQ outside `torch.inference_mode()`.

## Adapters and gradient targets

Adapters accept tensor logits and common structured outputs (`.logits`, `{"logits": ...}`, or a
tuple/list beginning with logits). Available gradient targets are exposed through
`adapter.target_names()`:

- U-Net: `decoder.block_i` and, when exposed, `segmentation_head`.
- U-Net + CBAM: the U-Net targets plus `decoder.cbam_i` when the model exposes `decoder_cbam` or
  `cbam_blocks`.
- SegFormer: `decode_head.fusion_i`, `decode_head.linear_fuse`, `decode_head.classifier`, and
  `decode_head.linear_pred`.

The package expects one `B=1` `BCHW` lesion output per LGUQ/PGUQ call.

## Current limitation

- v1 targets in-memory PyTorch models and adapters.
- The canonical package namespace is `src/wbbs_lguq`; `src/lguq`, `src/models`, `src/metrics`,
  `src/postprocess`, and `src/viz` are legacy/duplicate modules kept for compatibility.
- Checkpoint-loading conventions and the low-uncertainty reference-pool policy are deferred.

## Test

```bash
uv run --with torch --with numpy python -m unittest discover -s tests -v
```
