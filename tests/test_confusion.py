import numpy as np
import pytest

from tbml.confusion import confusion_stats


def test_counts_and_rates():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.0])
    s = confusion_stats(y_true, y_pred, threshold=0.5)
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (2, 1, 1, 3)
    assert s["sensitivity"] == pytest.approx(2 / 3)
    assert s["specificity"] == pytest.approx(3 / 4)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)


def test_threshold_is_strict():
    # A score exactly at the threshold is called negative.
    s = confusion_stats(np.array([1]), np.array([0.5]), threshold=0.5)
    assert s["tp"] == 0 and s["fn"] == 1


def test_no_positives_does_not_divide_by_zero():
    s = confusion_stats(np.zeros(4), np.full(4, 0.1), threshold=0.5)
    assert s["sensitivity"] == pytest.approx(0.0)
    assert s["specificity"] == pytest.approx(1.0)
