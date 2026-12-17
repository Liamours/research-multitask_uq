"""CPU checks of the UQ comparison against the MAUF-Net filtering rules."""
import pytest

from bs80k_baselines.uq_comparison import FITTED, METHODS, TARGETS, auc, fp, uq


def test_false_positive_is_high_score_and_ties_get_half_credit():
    assert auc([False, True, True, False], [1, 2, 3, 2]) == pytest.approx(0.875)


def test_fitting_excludes_test_labels():
    def record(index, label):
        return {'regions': [dict(region_id=1, ground_truth_overlap_pixels=index % 2, predicted_class=label,
                                 mean_feature=[index, label], metaseg_features=[index, label] * 7,
                                 mean_max_logit=3 - index, **{m: index for m in uq.DIRECT_METHODS})]}

    validation = {t: [record(i, label) for i in range(6)] for label, t in enumerate(TARGETS, 1)}
    test = [record(2, 2)]
    before = uq.score_view(FITTED, validation, test, 'malignant', METHODS)
    test[0]['regions'][0]['ground_truth_overlap_pixels'] = 1
    after = uq.score_view(FITTED, validation, test, 'malignant', METHODS)
    assert before == after
    assert set(before[1]) == set(METHODS)


def test_split_predictions_are_rematched_after_removal():
    record = dict(ground_truth_regions=[dict(ground_truth_id=1)],
                  overlaps=[dict(region_id=i, ground_truth_id=1, overlap_pixels=i) for i in (1, 2)])
    assert fp.greedy_lesion_counts(record, {1, 2}) == (1, 1)
    assert fp.greedy_lesion_counts(record, {1}) == (1, 0)
