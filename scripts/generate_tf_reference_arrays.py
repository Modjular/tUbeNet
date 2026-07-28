#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-off script: generates cached TensorFlow reference arrays for the
*cheap* parity test scenarios (loss/metric functions, individual model
blocks), so those routine `pytest` runs can verify the PyTorch port against
a frozen TF snapshot without needing TensorFlow installed at all.

Run ONCE (in an environment with both TensorFlow and PyTorch installed,
before/during the TF -> PyTorch cutover) whenever the TF reference
implementation or the cached test scenarios change:

    python scripts/generate_tf_reference_arrays.py

Writes tests/reference_data/reference_data.pt (a single torch.save'd nested
dict of numpy arrays / small torch state_dicts) and
tests/reference_data/metadata.json (library versions, git commit, seed, for
traceability).

Deliberately NOT included here: the full assembled model (four
n_classes/attention combinations) and the end-to-end OCTA prediction
scenario. Both need a full state_dict for the real ~58M-parameter
architecture (~230MB-1GB depending on configuration) to be reproducible,
which is impractical to check into git. Those two scenarios remain live
dual-framework tests (tests/unit/test_model_blocks_parity.py's full-model
cases, tests/integration/test_predict_segmentation_dask_parity.py),
importing the archived TF implementation from legacy_tf/ -- run them
on-demand in an environment with both TensorFlow and PyTorch installed,
not as part of the routine (TF-free) test suite.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
import torch

import convert_weights as cw
from legacy_tf import model as tf_model
import model as torch_model
from legacy_tf import tUbeNet_metrics as tf_metrics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "tests", "reference_data")


def _rand(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.random(shape).astype(np.float32)


def _to_torch_channels_first(arr):
    return torch.as_tensor(np.moveaxis(arr, -1, 1))


def generate_losses_metrics():
    def make_batch(n=2, z=4, x=4, y=4, n_classes=3, seed=0):
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, n_classes, size=(n, z, x, y))
        y_true = np.eye(n_classes, dtype=np.float32)[labels]
        y_pred = rng.random(size=(n, z, x, y, n_classes)).astype(np.float32) + 1e-3
        return y_true, y_pred

    data = {}
    y_true, y_pred = make_batch()
    tf_yt, tf_yp = tf.constant(y_true), tf.constant(y_pred)

    data["precision"] = {c: {"y_true": y_true, "y_pred": y_pred,
                              "value": float(tf_metrics.precision(tf_yt, tf_yp, pos_class=c).numpy())}
                          for c in [0, 1, 2]}
    data["recall"] = {c: {"y_true": y_true, "y_pred": y_pred,
                           "value": float(tf_metrics.recall(tf_yt, tf_yp, pos_class=c).numpy())}
                       for c in [0, 1, 2]}
    data["dice"] = {c: {"y_true": y_true, "y_pred": y_pred,
                         "value": float(tf_metrics.dice(tf_yt, tf_yp, pos_class=c).numpy())}
                     for c in [0, 1, 2]}
    data["softdice"] = {"y_true": y_true, "y_pred": y_pred,
                         "value": tf_metrics.softDice(tf_yt, tf_yp).numpy()}

    weights = [0.1, 1.0, 2.0]
    data["weighted_crossentropy"] = {"y_true": y_true, "y_pred": y_pred, "weights": weights,
                                      "value": tf_metrics.weighted_crossentropy(tf_yt, tf_yp, weights).numpy()}
    data["dice_ce_loss"] = {"y_true": y_true, "y_pred": y_pred,
                             "value": tf_metrics.diceCELoss(tf_yt, tf_yp).numpy()}

    y_true_b, y_pred_b = make_batch(n_classes=2)
    data["dice_bce_loss_binary"] = {"y_true": y_true_b, "y_pred": y_pred_b,
                                     "value": tf_metrics.diceBCELoss(tf.constant(y_true_b), tf.constant(y_pred_b)).numpy()}

    focal_fn = tf.keras.losses.CategoricalFocalCrossentropy(alpha=0.2, gamma=5, reduction=None)
    data["focal"] = {"y_true": y_true, "y_pred": y_pred, "alpha": 0.2, "gamma": 5,
                      "value": focal_fn(tf_yt, tf_yp).numpy()}

    macro_dice = {}
    for ignore_background in [False, True]:
        metric = tf_metrics.MacroDice(n_classes=3, ignore_background=ignore_background)
        batches = []
        for seed in range(3):
            yt, yp = make_batch(seed=seed)
            batches.append((yt, yp))
            metric.update_state(tf.constant(yt), tf.constant(yp))
        macro_dice[ignore_background] = {"batches": batches, "value": float(metric.result().numpy())}
    data["macro_dice"] = macro_dice

    return data


def generate_model_blocks():
    data = {}

    # AttnBlock, equal query/key channels
    tf.random.set_seed(0)
    channels, z, x, y, batch = 8, 4, 4, 4, 2
    tf_layer = tf_model.AttnBlock(channels=channels)
    query_np = _rand((batch, z, x, y, channels), seed=1)
    key_np = _rand((batch, z, x, y, channels), seed=2)
    tf_out = tf_layer(tf.constant(query_np), tf.constant(key_np)).numpy()
    torch_layer = torch_model.AttnBlock(channels=channels, query_channels=channels, key_channels=channels, y_dim=y)
    cw.load_attn_block(torch_layer, tf_layer)
    data["attn_equal"] = {"query": query_np, "key": key_np, "output": tf_out,
                           "config": dict(channels=channels, query_channels=channels, key_channels=channels, y_dim=y),
                           "state_dict": torch_layer.state_dict()}

    # AttnBlock, differing query/key channels
    tf.random.set_seed(1)
    channels, query_channels, key_channels, z, x, y, batch = 6, 6, 10, 4, 4, 4, 1
    tf_layer = tf_model.AttnBlock(channels=channels)
    query_np = _rand((batch, z, x, y, query_channels), seed=3)
    key_np = _rand((batch, z, x, y, key_channels), seed=4)
    tf_out = tf_layer(tf.constant(query_np), tf.constant(key_np)).numpy()
    torch_layer = torch_model.AttnBlock(channels=channels, query_channels=query_channels, key_channels=key_channels, y_dim=y)
    cw.load_attn_block(torch_layer, tf_layer)
    data["attn_differing"] = {"query": query_np, "key": key_np, "output": tf_out,
                               "config": dict(channels=channels, query_channels=query_channels, key_channels=key_channels, y_dim=y),
                               "state_dict": torch_layer.state_dict()}

    # EncodeBlock
    tf.random.set_seed(2)
    in_channels, channels, z, x, y, batch = 4, 8, 8, 8, 8, 2
    tf_layer = tf_model.EncodeBlock(channels=channels, alpha=0.2, dropout=0.0)
    x_np = _rand((batch, z, x, y, in_channels), seed=5)
    tf_out = tf_layer(tf.constant(x_np), training=False).numpy()
    torch_layer = torch_model.EncodeBlock(in_channels=in_channels, channels=channels, alpha=0.2, dropout=0.0)
    cw.load_encode_block(torch_layer, tf_layer)
    data["encode"] = {"input": x_np, "output": tf_out,
                       "config": dict(in_channels=in_channels, channels=channels, alpha=0.2, dropout=0.0),
                       "state_dict": torch_layer.state_dict()}

    # UBlock
    tf.random.set_seed(3)
    in_channels, channels, z, x, y, batch = 8, 16, 4, 4, 4, 2
    tf_layer = tf_model.UBlock(channels=channels, alpha=0.2)
    x_np = _rand((batch, z, x, y, in_channels), seed=6)
    tf_out = tf_layer(tf.constant(x_np)).numpy()
    torch_layer = torch_model.UBlock(in_channels=in_channels, channels=channels, alpha=0.2)
    cw.load_ublock(torch_layer, tf_layer)
    data["ublock"] = {"input": x_np, "output": tf_out,
                       "config": dict(in_channels=in_channels, channels=channels, alpha=0.2),
                       "state_dict": torch_layer.state_dict()}

    # DecodeBlock, concat path
    tf.random.set_seed(4)
    skip_channels, x_channels, channels, z, sp, batch = 3, 5, 8, 4, 4, 2
    tf_layer = tf_model.DecodeBlock(channels=channels, alpha=0.2)
    skip_np = _rand((batch, z, sp, sp, skip_channels), seed=7)
    x_np = _rand((batch, z, sp, sp, x_channels), seed=8)
    tf_out = tf_layer(tf.constant(skip_np), tf.constant(x_np), attention=False).numpy()
    torch_layer = torch_model.DecodeBlock(skip_channels=skip_channels, x_channels=x_channels, channels=channels, alpha=0.2, attention=False)
    cw.load_decode_block(torch_layer, tf_layer)
    data["decode_concat"] = {"skip": skip_np, "x": x_np, "output": tf_out,
                              "config": dict(skip_channels=skip_channels, x_channels=x_channels, channels=channels, alpha=0.2, attention=False),
                              "state_dict": torch_layer.state_dict()}

    # DecodeBlock, attention path
    tf.random.set_seed(5)
    skip_channels = channels = 8
    x_channels, z, sp, batch = 5, 4, 4, 1
    tf_layer = tf_model.DecodeBlock(channels=channels, alpha=0.2)
    skip_np = _rand((batch, z, sp, sp, skip_channels), seed=9)
    x_np = _rand((batch, z, sp, sp, x_channels), seed=10)
    tf_out = tf_layer(tf.constant(skip_np), tf.constant(x_np), attention=True).numpy()
    torch_layer = torch_model.DecodeBlock(skip_channels=skip_channels, x_channels=x_channels, channels=channels, alpha=0.2, attention=True, y_dim=sp)
    cw.load_decode_block(torch_layer, tf_layer)
    data["decode_attention"] = {"skip": skip_np, "x": x_np, "output": tf_out,
                                 "config": dict(skip_channels=skip_channels, x_channels=x_channels, channels=channels, alpha=0.2, attention=True, y_dim=sp),
                                 "state_dict": torch_layer.state_dict()}

    # EncoderOnlyOutput
    tf.random.set_seed(6)
    in_channels, z, sp, batch = 8, 2, 2, 2
    tf_layer = tf_model.EncoderOnlyOutput(channels=16, alpha=0.2)
    x_np = _rand((batch, z, sp, sp, in_channels), seed=11)
    tf_out = tf_layer(tf.constant(x_np)).numpy()
    torch_layer = torch_model.EncoderOnlyOutput(in_channels=in_channels, in_spatial_dims=(z, sp, sp), channels=16, alpha=0.2)
    cw.load_encoder_only_output(torch_layer, tf_layer)
    data["encoder_only_output"] = {"input": x_np, "output": tf_out,
                                    "config": dict(in_channels=in_channels, in_spatial_dims=(z, sp, sp), channels=16, alpha=0.2),
                                    "state_dict": torch_layer.state_dict()}

    return data


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Generating losses/metrics reference data...")
    losses_metrics = generate_losses_metrics()
    print("Generating individual model block reference data...")
    model_blocks = generate_model_blocks()

    reference_data = {
        "losses_metrics": losses_metrics,
        "model_blocks": model_blocks,
    }
    out_path = os.path.join(OUT_DIR, "reference_data.pt")
    torch.save(reference_data, out_path)
    print(f"Saved {out_path}")

    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()
    except Exception:
        git_commit = None

    metadata = {
        "tensorflow_version": tf.__version__,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "git_commit": git_commit,
        "seed_note": "see per-scenario tf.random.set_seed()/np.random.default_rng() calls in this script",
    }
    with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {os.path.join(OUT_DIR, 'metadata.json')}: {metadata}")


if __name__ == "__main__":
    main()
