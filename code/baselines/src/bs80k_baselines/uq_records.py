"""Extract MAUF-Net-compatible validation and test UQ records for the two BS-80K baselines.

Run from baselines-bs80k/src with the UQ repository's src on PYTHONPATH.
The AMP segmentation pass is kept separate from the full-precision gradient pass.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[3])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from paths_bridge import load_paths, resolve_path

import numpy as np
import torch
from tqdm import tqdm

from wbbs_lguq.evaluation.labeling import label_components
from wbbs_lguq.evaluation.region_features import describe_regions
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from .data import VIEWS, case_id, load_split, read_view
from .metrics import CLASSES
from .models import build

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]


def class_logits(raw, label, bone):
    if bone:
        # Binary softmax(0,z) recovers the source sigmoid for this class.
        z = raw[:, label - 1:label]
        return torch.cat([torch.zeros_like(z), z], dim=1), 1
    return raw[0], label


def records(base, layer, image, truth, view, case, amp):
    with torch.no_grad(), torch.autocast(device_type=image.device.type, enabled=amp):
        mask = base.predict(base, image, view)
    features = []
    handle = layer.register_forward_hook(lambda _, inputs, output: features.append(output.detach()))
    try:
        raw = base.forward(base.model, image, torch.tensor([view], device=image.device))
    finally:
        handle.remove()
    feature = features[0][0].float().cpu().numpy()
    for target, label in CLASSES.items():
        logits, index = class_logits(raw, label, base.name == 'bone_segnet')
        prob = logits.softmax(1)
        positive = mask == label
        ref = truth == label
        regions, truth_ids, overlaps = describe_regions(
            probabilities=prob[0].detach().cpu().numpy(), logits=logits[0].detach().cpu().numpy(),
            prediction=positive, ground_truth=ref, positive_class_index=index, features=feature)
        entries = []
        if regions:
            labels, count = label_components(positive, connectivity=8)
            assert count == len(regions)
            labels = torch.as_tensor(labels, device=image.device)
            scorer = LocalGradientsUQ(base, index)
            for r in regions:
                objective = scorer.region_target(prob, labels == r.region_id)
                norm = scorer._gradient_l1_norm(objective, list(layer.parameters()), retain_graph=True)
                entries.append(dict(region_id=r.region_id, area=r.area,
                                    ground_truth_overlap_pixels=r.ground_truth_overlap_pixels,
                                    mean_max_logit=r.mean_max_logit, predicted_class=label,
                                    metaseg_features=r.metaseg_features, mean_feature=r.mean_feature,
                                    lguq=float(norm), **r.scores))
        yield target, dict(case_id=case, height=int(ref.shape[0]), width=int(ref.shape[1]),
                           ground_truth_pixels=int(ref.sum()), regions=entries,
                           ground_truth_regions=[dict(ground_truth_id=i) for i in truth_ids],
                           overlaps=[dict(region_id=a, ground_truth_id=b, overlap_pixels=c)
                                     for a, b, c in overlaps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='directory with settings, checksums, best.pt and checkpoint_check.json')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run / 'settings.json').read_text())
    checkpoint = args.run / 'best.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest + '  best.pt' in (args.run / 'checksums.sha256').read_text().splitlines()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['epoch'] == json.loads((args.run / 'checkpoint_check.json').read_text())['best_epoch']
    base = build(cfg, PATHS["repositories"])
    base.model.load_state_dict(state['model'])
    base.model.eval().cuda().requires_grad_(False)
    layer = base.model.decoder5 if base.name == 'bone_segnet' else base.model.lesion['blocks'][-1]
    layer.requires_grad_(True)
    manifest = resolve_path(cfg['paths']['manifest'], PATHS)
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == json.loads((args.run / 'run.json').read_text())['manifest_sha256']
    splits = load_split(manifest)
    output = args.output / base.name
    output.mkdir(parents=True, exist_ok=True)
    info = dict(model=base.name, epoch=state['epoch'], sha256=digest, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), amp_masks=cfg['train']['amp'],
                layer=next(name for name, m in base.model.named_modules() if m is layer))
    (output / 'extraction.json').write_text(json.dumps(info, indent=2))
    print(info, flush=True)
    for split, part, expected in [('validation', 'val', 292), ('test', 'test', 293)]:
        assert len(splits[split]) == expected
        grouped = {(v, t): [] for v in VIEWS for t in CLASSES}
        for patient, study in tqdm(splits[split], desc=part, mininterval=5):
            for i, view in enumerate(VIEWS):
                image, ref = read_view(resolve_path(cfg['paths']['dataset_root'], PATHS), patient, study, view, cfg['lesion_variant'])
                x = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].cuda()
                for target, row in records(base, layer, x, ref, i, case_id(patient), cfg['train']['amp']):
                    grouped[view, target].append(row)
        for (view, target), values in grouped.items():
            dest = output / 'methods' / part / view / target
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / 'records.jsonl').open('w') as stream:
                for row in values:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
        print(part, 'complete', expected, flush=True)


if __name__ == '__main__':
    main()
