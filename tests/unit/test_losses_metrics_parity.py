"""Numerical parity tests: tUbeNet_metrics.py (PyTorch) vs a frozen
TensorFlow/Keras reference snapshot cached in tests/reference_data/.

Generated once via scripts/generate_tf_reference_arrays.py (see
tests/reference_data/metadata.json for the TF/torch/numpy versions and git
commit it was generated from) -- routine runs need only PyTorch installed,
no live TensorFlow import. Re-run that script and commit the regenerated
tests/reference_data/reference_data.pt if tUbeNet_metrics.py's expected
behaviour intentionally changes.

Pure tensor math (no conv/cuDNN ambiguity) -> tight tolerance.
"""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tUbeNet_metrics as metrics

REFERENCE_PATH = os.path.join(os.path.dirname(__file__), "..", "reference_data", "reference_data.pt")

RTOL = 1e-6
ATOL = 1e-6


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REFERENCE_PATH):
        pytest.skip(f"Reference data not found at {REFERENCE_PATH}; run scripts/generate_tf_reference_arrays.py")
    return torch.load(REFERENCE_PATH, weights_only=False)["losses_metrics"]


def _to_torch_channels_first(arr):
    # cached arrays are channels-last (N,Z,X,Y,C), matching how they were
    # originally generated against the TF reference
    return torch.as_tensor(np.moveaxis(arr, -1, 1))


@pytest.mark.parametrize("pos_class", [0, 1, 2])
def test_precision_parity(ref, pos_class):
    case = ref["precision"][pos_class]
    torch_val = metrics.precision(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"]), pos_class=pos_class
    ).item()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("pos_class", [0, 1, 2])
def test_recall_parity(ref, pos_class):
    case = ref["recall"][pos_class]
    torch_val = metrics.recall(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"]), pos_class=pos_class
    ).item()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("pos_class", [0, 1, 2])
def test_dice_parity(ref, pos_class):
    case = ref["dice"][pos_class]
    torch_val = metrics.dice(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"]), pos_class=pos_class
    ).item()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


def test_softdice_parity(ref):
    case = ref["softdice"]
    torch_val = metrics.softDice(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"])
    ).numpy()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


def test_weighted_crossentropy_parity(ref):
    case = ref["weighted_crossentropy"]
    torch_val = metrics.weighted_crossentropy(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"]), case["weights"]
    ).numpy()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


def test_dice_ce_loss_parity(ref):
    case = ref["dice_ce_loss"]
    torch_val = metrics.diceCELoss(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"])
    ).numpy()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


def test_dice_bce_loss_parity_binary(ref):
    case = ref["dice_bce_loss_binary"]
    torch_val = metrics.diceBCELoss(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"])
    ).numpy()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


def test_categorical_focal_crossentropy_parity(ref):
    case = ref["focal"]
    torch_val = metrics.categorical_focal_crossentropy(
        _to_torch_channels_first(case["y_true"]), _to_torch_channels_first(case["y_pred"]),
        alpha=case["alpha"], gamma=case["gamma"],
    ).numpy()
    np.testing.assert_allclose(torch_val, case["value"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("ignore_background", [False, True])
def test_macro_dice_parity(ref, ignore_background):
    case = ref["macro_dice"][ignore_background]
    torch_metric = metrics.MacroDice(n_classes=3, ignore_background=ignore_background)
    for y_true, y_pred in case["batches"]:
        torch_metric.update(_to_torch_channels_first(y_true), _to_torch_channels_first(y_pred))
    torch_val = torch_metric.compute().item()
    np.testing.assert_allclose(torch_val, case["value"], rtol=RTOL, atol=ATOL)


def test_macro_dice_reset_produces_clean_state(ref):
    case = ref["macro_dice"][False]
    y_true, y_pred = case["batches"][0]
    metric = metrics.MacroDice(n_classes=3)
    metric.update(_to_torch_channels_first(y_true), _to_torch_channels_first(y_pred))
    metric.reset()
    assert torch.all(metric.intersection == 0)
    assert torch.all(metric.denominator == 0)
