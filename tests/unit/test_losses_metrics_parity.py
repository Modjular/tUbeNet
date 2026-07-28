"""Numerical parity tests: tUbeNet_metrics.py (TensorFlow/Keras) vs
tUbeNet_metrics_torch.py (PyTorch port).

Pure tensor math (no conv/cuDNN ambiguity) -> tight tolerance. Requires both
TensorFlow and PyTorch installed side by side (see tests/conftest.py / plan
doc for the dual-framework parity-test environment).
"""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
torch = pytest.importorskip("torch")

import tUbeNet_metrics as tf_metrics
import tUbeNet_metrics_torch as torch_metrics

pytestmark = pytest.mark.parity

RTOL = 1e-6
ATOL = 1e-6


def _make_batch(n=2, z=4, x=4, y=4, n_classes=3, seed=0):
    """One-hot y_true (channels-last, (N,Z,X,Y,C)) and unnormalised positive
    y_pred of the same shape, both as float32 numpy arrays."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_classes, size=(n, z, x, y))
    y_true = np.eye(n_classes, dtype=np.float32)[labels]  # (N,Z,X,Y,C)
    y_pred = rng.random(size=(n, z, x, y, n_classes)).astype(np.float32) + 1e-3
    return y_true, y_pred


def _to_tf(arr):
    return tf.constant(arr)


def _to_torch_channels_first(arr):
    # (N,Z,X,Y,C) -> (N,C,Z,X,Y)
    return torch.as_tensor(np.moveaxis(arr, -1, 1))


@pytest.mark.parametrize("pos_class", [0, 1, 2])
def test_precision_parity(pos_class):
    y_true, y_pred = _make_batch()
    tf_val = tf_metrics.precision(_to_tf(y_true), _to_tf(y_pred), pos_class=pos_class).numpy()
    torch_val = torch_metrics.precision(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred), pos_class=pos_class
    ).item()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("pos_class", [0, 1, 2])
def test_recall_parity(pos_class):
    y_true, y_pred = _make_batch()
    tf_val = tf_metrics.recall(_to_tf(y_true), _to_tf(y_pred), pos_class=pos_class).numpy()
    torch_val = torch_metrics.recall(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred), pos_class=pos_class
    ).item()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("pos_class", [0, 1, 2])
def test_dice_parity(pos_class):
    y_true, y_pred = _make_batch()
    tf_val = tf_metrics.dice(_to_tf(y_true), _to_tf(y_pred), pos_class=pos_class).numpy()
    torch_val = torch_metrics.dice(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred), pos_class=pos_class
    ).item()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


def test_softdice_parity():
    y_true, y_pred = _make_batch()
    tf_val = tf_metrics.softDice(_to_tf(y_true), _to_tf(y_pred)).numpy()
    torch_val = torch_metrics.softDice(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred)
    ).numpy()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


def test_weighted_crossentropy_parity():
    y_true, y_pred = _make_batch()
    weights = [0.1, 1.0, 2.0]
    tf_val = tf_metrics.weighted_crossentropy(_to_tf(y_true), _to_tf(y_pred), weights).numpy()
    torch_val = torch_metrics.weighted_crossentropy(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred), weights
    ).numpy()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


def test_dice_ce_loss_parity():
    y_true, y_pred = _make_batch()
    tf_val = tf_metrics.diceCELoss(_to_tf(y_true), _to_tf(y_pred)).numpy()
    torch_val = torch_metrics.diceCELoss(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred)
    ).numpy()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


def test_dice_bce_loss_parity_binary():
    y_true, y_pred = _make_batch(n_classes=2)
    tf_val = tf_metrics.diceBCELoss(_to_tf(y_true), _to_tf(y_pred)).numpy()
    torch_val = torch_metrics.diceBCELoss(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred)
    ).numpy()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


def test_categorical_focal_crossentropy_parity():
    y_true, y_pred = _make_batch()
    tf_loss_fn = tf.keras.losses.CategoricalFocalCrossentropy(alpha=0.2, gamma=5, reduction=None)
    tf_val = tf_loss_fn(_to_tf(y_true), _to_tf(y_pred)).numpy()
    torch_val = torch_metrics.categorical_focal_crossentropy(
        _to_torch_channels_first(y_true), _to_torch_channels_first(y_pred), alpha=0.2, gamma=5
    ).numpy()
    np.testing.assert_allclose(torch_val, tf_val, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("ignore_background", [False, True])
def test_macro_dice_parity(ignore_background):
    n_classes = 3
    tf_metric = tf_metrics.MacroDice(n_classes=n_classes, ignore_background=ignore_background)
    torch_metric = torch_metrics.MacroDice(n_classes=n_classes, ignore_background=ignore_background)

    for seed in range(3):
        y_true, y_pred = _make_batch(seed=seed)
        tf_metric.update_state(_to_tf(y_true), _to_tf(y_pred))
        torch_metric.update(_to_torch_channels_first(y_true), _to_torch_channels_first(y_pred))

    tf_val = tf_metric.result().numpy()
    torch_val = torch_metric.compute().item()
    np.testing.assert_allclose(torch_val, tf_val, rtol=RTOL, atol=ATOL)


def test_macro_dice_reset_produces_clean_state():
    metric = torch_metrics.MacroDice(n_classes=3)
    y_true, y_pred = _make_batch()
    metric.update(_to_torch_channels_first(y_true), _to_torch_channels_first(y_pred))
    metric.reset()
    assert torch.all(metric.intersection == 0)
    assert torch.all(metric.denominator == 0)
