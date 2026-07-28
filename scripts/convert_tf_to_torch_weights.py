#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert an existing TensorFlow/Keras tUbeNet checkpoint (.h5/.weights.h5)
into a PyTorch state_dict (.pt), so existing trained models -- including the
pretrained weights referenced in the README -- can be used with the PyTorch
tUbeNet without retraining.

Requires both TensorFlow and PyTorch installed; only needed once per
checkpoint. The TF side is the archived implementation in legacy_tf/ (see
legacy_tf/README.md).

Usage:
    python scripts/convert_tf_to_torch_weights.py \
        --tf_weights path/to/model.weights.h5 \
        --out path/to/model.pt \
        --n_classes 2 --input_dims 64
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from convert_weights import load_tf_weights_into_torch_model
from legacy_tf.model import tUbeNet as TFtUbeNet
from model import tUbeNet as TorchtUbeNet


def main(args):
    tf_wrapper = TFtUbeNet(n_classes=args.n_classes, input_dims=args.input_dims, attention=args.attention)
    tf_model = tf_wrapper.load_weights(filename=args.tf_weights, loss='DICE CE')

    torch_model = TorchtUbeNet(n_classes=args.n_classes, input_dims=args.input_dims, attention=args.attention)
    load_tf_weights_into_torch_model(torch_model, tf_model)

    torch.save(torch_model.state_dict(), args.out)
    print(f"Saved converted PyTorch weights to {args.out}")


def parse_dims(values):
    if len(values) == 1:
        return (values[0], values[0], values[0])
    elif len(values) == 3:
        return tuple(values)
    raise argparse.ArgumentTypeError(
        "input_dims must be either a single value (e.g. --input_dims 64) "
        "or three values (e.g. --input_dims 64 64 32)."
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Convert a TensorFlow/Keras tUbeNet checkpoint to a PyTorch state_dict."
    )
    parser.add_argument("--tf_weights", type=str, required=True,
                         help="Path to trained TF/Keras weights (.h5 or .weights.h5).")
    parser.add_argument("--out", type=str, required=True,
                         help="Output path for the converted PyTorch state_dict (.pt).")
    parser.add_argument("--n_classes", type=int, default=2,
                         help="Number of classes the checkpoint was trained with.")
    parser.add_argument("--input_dims", type=int, nargs="+", default=[64, 64, 64],
                         help="Volume dimensions the checkpoint was trained with. "
                              "Provide 1 value (isotropic) or 3 values (anisotropic).")
    parser.add_argument("--attention", action="store_true",
                         help="Set if the checkpoint was trained with --attention.")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.input_dims = parse_dims(args.input_dims)
    main(args)
