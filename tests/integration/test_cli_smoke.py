"""End-to-end CLI smoke test: preprocessing.py -> train.py -> predict.py ->
test.py, run back-to-back on the real OCTA fixture data with tiny
epoch/step counts, asserting the documented four-script workflow (see
README) still runs end-to-end without crashing after the PyTorch port and
produces the expected output files. Not a parity or correctness check.
"""
import argparse
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import predict as predict_cli
import preprocessing
import test as test_cli
import train as train_cli

pytestmark = pytest.mark.slow

VOLUME_DIMS = (32, 32, 32)
N_CLASSES = 2


def _find_file_ending(directory, suffix):
    matches = [f for f in os.listdir(directory) if f.endswith(suffix)]
    assert matches, f"expected a file ending in {suffix!r} in {directory}, found {os.listdir(directory)}"
    return os.path.join(directory, matches[0])


def test_full_cli_workflow_runs_end_to_end(tmp_path, octa_image_path, octa_label_path):
    preprocessed_dir = tmp_path / "preprocessed"
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output"
    for d in (preprocessed_dir, model_dir, output_dir):
        d.mkdir()

    # --- preprocessing.py ---
    # val_fraction=0 (no train/test split): the real OCTA volume is only 64
    # slices deep in Z, and a 20% split would leave a test split shallower
    # than the 32^3 minimum patch size the architecture requires (5 pooling
    # stages). This smoke test is about exercising the CLI wiring
    # end-to-end, not train/val split sizing, so one header set is reused
    # for train/predict/test below.
    preprocessing.main(argparse.Namespace(
        image_directory=octa_image_path,
        label_directory=octa_label_path,
        output_path=str(preprocessed_dir),
        chunks=VOLUME_DIMS,
        val_fraction=0.0,
        crop=False,
    ))

    headers_dir = preprocessed_dir / "headers"
    assert headers_dir.is_dir() and list(headers_dir.iterdir())

    # --- train.py ---
    train_cli.main(argparse.Namespace(
        data_headers=str(headers_dir),
        val_headers=None,
        model_path=str(model_dir),
        model_weights_file=None,
        output_path=str(output_dir),
        volume_dims=VOLUME_DIMS,
        n_epochs=1,
        steps_per_epoch=2,
        batch_size=2,
        dataset_weighting=None,
        loss="DICE BCE",
        lr0=1e-3,
        class_weights=None,
        n_classes=N_CLASSES,
        fine_tune=False,
        binary_output=False,
        no_augment=True,  # matches the CLI default (no --no_augment flag -> augment=True)
        attention=False,
    ))

    trained_model_path = _find_file_ending(str(model_dir), "_trained_model.pt")

    # --- predict.py ---
    predict_dir = output_dir / "predict"
    predict_dir.mkdir()
    predict_cli.main(argparse.Namespace(
        data_headers=str(headers_dir),
        model_path=trained_model_path,
        output_path=str(predict_dir),
        tiff_path=None,
        volume_dims=VOLUME_DIMS,
        overlap=None,
        binary_output=False,
        preview=False,
        attention=False,
        n_classes=N_CLASSES,
    ))
    assert list(predict_dir.iterdir()), "predict.py produced no output"

    # --- test.py ---
    eval_dir = output_dir / "eval"
    eval_dir.mkdir()
    test_cli.main(argparse.Namespace(
        data_headers=str(headers_dir),
        model_path=trained_model_path,
        output_path=str(eval_dir),
        volume_dims=VOLUME_DIMS,
        overlap=None,
        prob_output=True,
        attention=False,
        n_classes=N_CLASSES,
    ))
    assert list(eval_dir.iterdir()), "test.py produced no output"
