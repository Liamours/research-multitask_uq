"""Recalculate UQ filters, region AUC, lesion-bearing Dice and FROC from the two saved sets of records."""
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

_CODE_DIR = str(Path(__file__).resolve().parents[3])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from paths_bridge import load_paths, resolve_path

PATHS = load_paths(start=Path(__file__).resolve())
ROOT = PATHS["root"]
DRAFT = PATHS["repositories"] / 'draft_writing'
sys.path.insert(0, str(DRAFT / 'scripts'))
from filtered_dice import compute, false_positives as fp
from sample_figures import uq

RUN = PATHS["results"] / 'baselines/mauf_split-100epochs-261212'
OUT = PATHS["results"] / 'uncertainty_quantification/mauf_split-100epochs-261213'
CONFIG = json.loads((DRAFT / 'configs/filtered_dice.json').read_text())
METHODS = list(CONFIG['methods'])
VIEWS = CONFIG['views']
TARGETS = CONFIG['joint_targets']
LEVELS = CONFIG['false_positives']['froc_levels'] + [0.94]
FITTED = uq.load_fitted_scores(resolve_path(CONFIG['paths']['fitted_scores_module'], PATHS))


def save(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    n = int(labels.sum())
    if not 0 < n < len(labels):
        raise ValueError('Undefined AUC')
    return (rankdata(scores)[labels].sum() - n * (n + 1) / 2) / (n * (len(labels) - n))


def validate(model):
    run = RUN / model
    info = json.loads((OUT / model / 'extraction.json').read_text())
    assert info['model'] == model and info['epoch'] == json.loads((run / 'test_summary.json').read_text())['best_epoch']
    assert info['sha256'] + '  best.pt' in (run / 'checksums.sha256').read_text().splitlines()
    manifest = resolve_path(json.loads((run / 'settings.json').read_text())['paths']['manifest'], PATHS)
    with manifest.open() as f:
        data = list(csv.DictReader(f))
    with (run / 'test_per_image_dice.csv').open() as f:
        original = {(r['case'], r['view'], r['target']): r for r in csv.DictReader(f)}
    checked, changed = 0, 0
    for split, part, n in [('validation', 'val', 292), ('test', 'test', 293)]:
        patients = {f"bs80k_{int(r['patient_id'].split('_')[1]):04d}" for r in data
                    if r['mask_set'] == 'skeleton_masks' and r['split'] == split}
        for view in VIEWS:
            for target in TARGETS:
                records = uq.read_records(OUT, model, part, view, target)
                assert len(records) == len(patients) == n and {r['case_id'] for r in records} == patients
                if part == 'val':
                    continue
                for r in records:
                    ref = original[r['case_id'], view, target]
                    areas = sum(i['area'] for i in r['regions'])
                    hits = sum(i['ground_truth_overlap_pixels'] for i in r['regions'])
                    assert r['ground_truth_pixels'] == int(ref['truth_pixels'])
                    dice = compute.unit_dice(areas, hits, r['ground_truth_pixels'])
                    counts = fp.greedy_lesion_counts(r, {i['region_id'] for i in r['regions']})
                    checked += 1
                    if (areas != int(ref['predicted_pixels']) or (1. if dice is None else dice) != float(ref['dice'])
                            or counts != (int(ref['matched_lesions']), int(ref['false_regions']))):
                        changed += 1
    assert checked == 1172
    print(model, 'reference differences', changed, 'of', checked)
    return changed


def evaluate(model, details):
    changed = validate(model)
    calibration, scores = {}, []
    for view in VIEWS:
        val = {t: uq.read_records(OUT, model, 'val', view, t) for t in TARGETS}
        calibration[view] = {}
        for target in TARGETS:
            test = uq.read_records(OUT, model, 'test', view, target)
            features = uq.pooled(val[target], 'metaseg_features')
            classifier = FITTED.MetaSegClassifier.fit(features, uq.false_positive_flags(val[target]))
            calibration[view][target] = asdict(classifier)
            vs, ts = uq.score_view(FITTED, val, test, target, METHODS)
            np.testing.assert_allclose(classifier.score(uq.pooled(test, 'metaseg_features')), ts['metaseg'])
            tp = ~np.asarray(uq.false_positive_flags(val[target]))
            flags = uq.false_positive_flags(test)
            keys = [(r['case_id'], region['region_id']) for r in test for region in r['regions']]
            for i, (case, region) in enumerate(keys):
                scores.append(dict(case=case, view=view, target=target, region_id=region,
                                   false_positive=int(flags[i]), **{m: ts[m][i] for m in METHODS}))
            for method in METHODS:
                assert np.isfinite(vs[method]).all() and np.isfinite(ts[method]).all()
                threshold = np.quantile(np.asarray(vs[method])[tp], CONFIG['quantile'])
                details.append(dict(model=model, view=view, target=target, method=method, val_regions=len(tp),
                                    val_true=int(tp.sum()), threshold=threshold, test_regions=len(flags),
                                    test_false=sum(flags), region_auc=auc(flags, ts[method])))
    save(model + '/test_region_scores.csv', scores)
    (OUT / model / 'metaseg.json').write_text(json.dumps(calibration, default=lambda x: x.tolist(),
                                                        indent=2, allow_nan=False))
    dice = {}
    for t in TARGETS:
        args = FITTED, OUT, model, VIEWS, t, TARGETS, METHODS, CONFIG['quantile']
        dice[t] = compute.model_dice(*args)
        assert dice[t]['lb_units_no_uq'] == dict(malignant=203, benign=473)[t]
        for method in METHODS:
            assert dice[t]['lb_units_' + method] == dice[t]['lb_units_no_uq']
    opts = CONFIG['false_positives']
    froc = fp.model_false_positives(FITTED, OUT, model, VIEWS, 'malignant', TARGETS, METHODS,
                                    CONFIG['quantile'], LEVELS, opts['random_draws'], opts['seed'])
    assert froc['truth_lesions'] == 703 and froc['cases'] == 293
    (OUT / model / 'froc.json').write_text(json.dumps(froc, indent=2, allow_nan=False))
    for method in ['no_uq', *METHODS]:
        item = froc['no_uq'] if method == 'no_uq' else froc['methods'][method]
        aucs = [x['region_auc'] for x in details if x['method'] == method and x['model'] == model]
        assert len(aucs) == (0 if method == 'no_uq' else 4)
        yield dict(model=model, method=method, malignant_dice=dice['malignant']['lb_' + method],
                   benign_dice=dice['benign']['lb_' + method], matched=round(item['sensitivity'] * 703),
                   sensitivity=item['sensitivity'], fp_per_case=item['fp_per_case'],
                   region_auc=np.mean(aucs) if aucs else '', false_regions=item['false_regions'],
                   true_regions_kept=item['true_regions_kept'],
                   **{f'sensitivity_at_{level}': item.get('at_levels', {}).get(level, '') for level in LEVELS},
                   reference_differences=changed)


if __name__ == '__main__':
    summary, details = [], []
    for model in ['bone_segnet', 'joint_unet']:
        summary.extend(evaluate(model, details))
    save('comparison.csv', summary)
    save('thresholds_and_auc.csv', details)
