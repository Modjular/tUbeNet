"""Argparse contract tests for the CLI entry points (train.py, predict.py, test.py,
preprocessing.py). These guard the documented CLI surface staying stable across the
TF -> PyTorch migration -- README-documented commands should keep working unchanged.

train.py/predict.py/test.py import `model.py`, which currently (pre-cutover) requires
TensorFlow to be installed; these tests are skipped if it isn't available. After the
model.py cutover to PyTorch (milestone 6) this import chain will require torch instead.
"""
import argparse

import pytest

pytest.importorskip("tensorflow")

import preprocessing
import predict as predict_cli
import test as test_cli
import train as train_cli


# ---------------------------------------------------------------------------
# parse_dims / parse_chunks helpers (identical logic, duplicated across scripts)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("module", [train_cli, predict_cli, test_cli])
def test_parse_dims_single_value_is_isotropic(module):
    assert module.parse_dims([64]) == (64, 64, 64)


@pytest.mark.parametrize("module", [train_cli, predict_cli, test_cli])
def test_parse_dims_three_values_passthrough(module):
    assert module.parse_dims([32, 64, 128]) == (32, 64, 128)


@pytest.mark.parametrize("module", [train_cli, predict_cli, test_cli])
def test_parse_dims_rejects_two_values(module):
    with pytest.raises(argparse.ArgumentTypeError):
        module.parse_dims([32, 64])


def test_parse_chunks_single_value_is_isotropic():
    assert preprocessing.parse_chunks([64]) == (64, 64, 64)


def test_parse_chunks_three_values_passthrough():
    assert preprocessing.parse_chunks([32, 64, 128]) == (32, 64, 128)


def test_parse_chunks_rejects_four_values():
    with pytest.raises(argparse.ArgumentTypeError):
        preprocessing.parse_chunks([1, 2, 3, 4])


# ---------------------------------------------------------------------------
# argparse contracts: required args, defaults, choices
# ---------------------------------------------------------------------------
def test_train_parser_requires_data_headers_model_path_output_path():
    parser = train_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_train_parser_defaults():
    parser = train_cli.build_parser()
    args = parser.parse_args(
        ["--data_headers", "headers/", "--model_path", "model/", "--output_path", "out/"]
    )
    assert args.volume_dims == [64, 64, 64]
    assert args.n_epochs == 100
    assert args.steps_per_epoch == 100
    assert args.batch_size == 6
    assert args.loss == "DICE BCE"
    assert args.lr0 == 1e-3
    assert args.n_classes == 2
    assert args.val_headers is None
    assert args.model_weights_file is None
    assert args.fine_tune is False
    assert args.attention is False


def test_train_parser_loss_choices_enforced():
    parser = train_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--data_headers", "headers/",
                "--model_path", "model/",
                "--output_path", "out/",
                "--loss", "not_a_real_loss",
            ]
        )


def test_predict_parser_requires_data_headers_model_path_output_path():
    parser = predict_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_predict_parser_defaults():
    parser = predict_cli.build_parser()
    args = parser.parse_args(
        ["--data_headers", "headers/", "--model_path", "model.h5", "--output_path", "out/"]
    )
    assert args.volume_dims == [64, 64, 64]
    assert args.overlap is None
    assert args.n_classes == 2
    assert args.preview is False
    assert args.attention is False
    assert args.tiff_path is None


def test_test_parser_requires_data_headers_model_path_output_path():
    parser = test_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_test_parser_defaults():
    parser = test_cli.build_parser()
    args = parser.parse_args(
        ["--data_headers", "headers/", "--model_path", "model.h5", "--output_path", "out/"]
    )
    assert args.volume_dims == [64, 64, 64]
    assert args.overlap is None
    assert args.n_classes == 2
    assert args.prob_output is False
    assert args.attention is False


def test_preprocessing_parser_requires_image_directory_and_output_path():
    parser = preprocessing.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_preprocessing_parser_defaults():
    parser = preprocessing.build_parser()
    args = parser.parse_args(["--image_directory", "img/", "--output_path", "out/"])
    assert args.label_directory is None
    assert args.chunks == [64, 64, 64]
    assert args.val_fraction == 0.0
    assert args.crop is False
