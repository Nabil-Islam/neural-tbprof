import numpy as np

from tbml.thresholds import pick_threshold


def test_default_threshold_kept_when_it_meets_targets():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.2, 0.1])
    thr, matched = pick_threshold(y_true, y_pred, target_sens=0.9, target_spec=0.9)
    assert thr == 0.5 and matched


def test_sweep_finds_threshold_meeting_both_floors():
    # Positives score low, so 0.5 misses them; a lower cutoff still separates.
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([0.3, 0.25, 0.1, 0.05, 0.0])
    thr, matched = pick_threshold(y_true, y_pred, target_sens=1.0, target_spec=1.0)
    assert matched
    calls = y_pred >= thr
    assert calls[y_true == 1].all() and not calls[y_true == 0].any()


def test_falls_back_to_youden_when_floors_unreachable():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0.6, 0.6, 0.4, 0.4])  # uninformative
    _, matched = pick_threshold(y_true, y_pred, target_sens=0.99, target_spec=0.99)
    assert not matched
