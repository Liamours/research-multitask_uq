import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

from monitor_nnunet_eta import find_logs, human_duration, parse_progress

SAMPLE_LOG = """\
2026-08-29 13:00:00.000000: Epoch 0
2026-08-29 13:00:00.000000: Current learning rate: 0.01
2026-08-29 13:02:00.000000: Epoch time: 120.0 s
2026-08-29 13:02:00.000000: Epoch 1
2026-08-29 13:04:00.000000: Epoch time: 100.0 s
2026-08-29 13:04:00.000000: Epoch 2
2026-08-29 13:05:40.000000: Epoch time: 100.0 s
"""


def test_parse_progress_computes_eta_from_recent_epochs():
    progress = parse_progress(SAMPLE_LOG, total_epochs=100, window=5)
    assert progress["completed_epochs"] == 3
    assert progress["current_epoch"] == 2
    assert progress["avg_epoch_time_s"] == 106.67
    assert progress["remaining_epochs"] == 97
    assert progress["eta_seconds"] == round((120.0 + 100.0 + 100.0) / 3 * 97, 1)


def test_parse_progress_no_epochs_yet_returns_no_eta():
    progress = parse_progress("2026-08-29 13:00:00: starting up\n", total_epochs=100)
    assert progress["completed_epochs"] == 0
    assert progress["avg_epoch_time_s"] is None
    assert progress["eta_seconds"] is None


def test_human_duration_formats_hours_and_minutes():
    assert human_duration(90) == "1m30s"
    assert human_duration(3725) == "1h02m"


def test_find_logs_returns_every_log_oldest_first_across_resumes(tmp_path):
    """nnU-Net starts a new training_log_*.txt on every --c resume. A monitor reading only the
    newest file would under-count progress from before the resume, the exact bug this guards."""
    first = tmp_path / "training_log_2026_8_29_10_00_00.txt"
    second = tmp_path / "training_log_2026_8_29_10_05_00.txt"
    first.write_text("first\n")
    second.write_text("second\n")

    logs = find_logs(tmp_path)

    assert logs == [first, second]


def test_parse_progress_aggregates_epochs_across_a_resume():
    before_resume = "2026-08-29 13:00:00: Epoch 0\n2026-08-29 13:01:00: Epoch time: 60.0 s\n"
    after_resume = "2026-08-29 13:02:00: Epoch 1\n2026-08-29 13:03:00: Epoch time: 60.0 s\n"

    progress = parse_progress(before_resume + "\n" + after_resume, total_epochs=2)

    assert progress["completed_epochs"] == 2
    assert progress["current_epoch"] == 1
    assert progress["remaining_epochs"] == 0
