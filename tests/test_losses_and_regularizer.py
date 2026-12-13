import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from tbml.losses import compute_pos_weight, make_masked_weighted_bce, masked_binary_crossentropy  # noqa: E402
from tbml.models import AnchorRegularizer  # noqa: E402


def test_masked_bce_ignores_nan_labels():
    y_pred = tf.constant([[0.9, 0.2]], dtype=tf.float32)
    with_nan = masked_binary_crossentropy(tf.constant([[1.0, np.nan]]), y_pred)
    only_first = masked_binary_crossentropy(tf.constant([[1.0]]), y_pred[:, :1])
    assert float(with_nan) == pytest.approx(float(only_first), rel=1e-5)


def test_weighted_bce_with_unit_weights_matches_unweighted():
    y_true = tf.constant([[1.0, 0.0], [np.nan, 1.0]])
    y_pred = tf.constant([[0.7, 0.3], [0.5, 0.6]])
    weighted = make_masked_weighted_bce(tf.constant([1.0, 1.0]))(y_true, y_pred)
    plain = masked_binary_crossentropy(y_true, y_pred)
    assert float(weighted) == pytest.approx(float(plain), rel=1e-5)


def test_pos_weight_is_sqrt_neg_over_pos():
    y = np.array([[1, 0], [0, 0], [0, 1], [0, np.nan]], dtype=float)
    w = compute_pos_weight(y).numpy()
    assert w[0] == pytest.approx(np.sqrt(3 / 1), rel=1e-5)
    assert w[1] == pytest.approx(np.sqrt(2 / 1), rel=1e-5)


def test_anchor_regularizer_is_zero_at_anchor_and_l2_away_from_it():
    w0 = np.array([[1.0, -2.0], [0.5, 0.0]], dtype=np.float32)
    reg = AnchorRegularizer(w0, strength=0.1)
    assert float(reg(tf.constant(w0))) == pytest.approx(0.0)
    assert float(reg(tf.constant(w0 + 1.0))) == pytest.approx(0.1 * 4.0)


def test_anchor_regularizer_config_round_trip():
    w0 = np.eye(2, dtype=np.float32)
    reg = AnchorRegularizer.from_config(AnchorRegularizer(w0, 0.5).get_config())
    np.testing.assert_allclose(reg.w_init, w0)
    assert reg.strength == 0.5
