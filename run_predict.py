#!/usr/bin/env python3
"""tUbeNet inference: segment a 3D grayscale volume with a trained model.

Loads a tiff volume, runs the model over overlapping patches (blended with a
Hann window to avoid seams), and writes the predicted labels back out as a
tiff. This is a from-memory implementation aimed at readability rather than
scale -- very large volumes may need chunked/out-of-core processing added
later.
"""

import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import numpy as np
import tensorflow as tf
import tifffile as tiff
from scipy.signal.windows import general_hamming
from tqdm import tqdm

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv3D, Conv3DTranspose, MaxPooling3D, LeakyReLU,
    Dropout, GroupNormalization, concatenate,
)

K = tf.keras.backend
K.set_image_data_format("channels_last")

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

class AttnBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32):
        super().__init__()
        self.Wq = Conv3D(channels, 3, padding="same", kernel_initializer="he_uniform")
        self.Wk = Conv3D(channels, 3, padding="same", kernel_initializer="he_uniform")
        self.map = Conv3D(channels, 1, activation="sigmoid", padding="same", kernel_initializer="he_uniform")

    def call(self, query, key):
        w_query = self.Wq(query)
        w_key = self.Wk(key)
        dot_prod = tf.matmul(w_query, w_key, transpose_b=True)
        attn_map = self.map(dot_prod)
        return attn_map * query


class EncodeBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32, alpha=0.2, dropout=0.3):
        super().__init__()
        self.conv1 = Conv3D(channels, 3, padding="same", kernel_initializer="he_uniform")
        self.conv2 = Conv3D(channels, 3, padding="same", kernel_initializer="he_uniform")
        self.norm = GroupNormalization(groups=channels // 4, axis=4)
        self.lrelu = LeakyReLU(negative_slope=alpha)
        self.pool = MaxPooling3D(pool_size=2)
        self.dropout = Dropout(dropout)

    def call(self, x):
        x = self.norm(self.lrelu(self.conv1(x)))
        x = self.norm(self.lrelu(self.conv2(x)))
        return self.dropout(self.pool(x))


class UBlock(tf.keras.layers.Layer):
    """Bridge block at the base of the U, between encoder and decoder."""

    def __init__(self, channels=1024, alpha=0.2):
        super().__init__()
        self.conv1 = Conv3D(channels, 3, padding="same", kernel_initializer="he_uniform")
        self.conv2 = Conv3D(channels // 2, 3, padding="same", kernel_initializer="he_uniform")
        self.norm = GroupNormalization(groups=channels // 4, axis=4)
        self.lrelu = LeakyReLU(negative_slope=alpha)

    def call(self, x):
        x = self.norm(self.lrelu(self.conv1(x)))
        return self.lrelu(self.conv2(x))


class DecodeBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32, alpha=0.2):
        super().__init__()
        self.transpose = Conv3DTranspose(channels, 2, strides=2, padding="same", kernel_initializer="he_uniform")
        self.conv = Conv3D(channels, 3, padding="same", kernel_initializer="he_uniform")
        self.attn = AttnBlock(channels=channels)
        self.norm = GroupNormalization(groups=channels // 4, axis=4)
        self.lrelu = LeakyReLU(negative_slope=alpha)

    def call(self, skip, x, attention=False):
        merged = self.attn(skip, x) if attention else concatenate([skip, x], axis=4)
        x = self.norm(self.lrelu(self.transpose(merged)))
        return self.norm(self.lrelu(self.conv(x)))


def build_model(volume_dims, n_classes=2, attention=False, dropout=0.3, alpha=0.2):
    inputs = Input((*volume_dims, 1))

    block1 = EncodeBlock(32, alpha, dropout)(inputs)
    block2 = EncodeBlock(64, alpha, dropout)(block1)
    block3 = EncodeBlock(128, alpha, dropout)(block2)
    block4 = EncodeBlock(256, alpha, dropout)(block3)
    block5 = EncodeBlock(512, alpha, dropout)(block4)

    bridge = UBlock(1024, alpha)(block5)

    up1 = DecodeBlock(512, alpha)(block5, bridge, attention=attention)
    up2 = DecodeBlock(256, alpha)(block4, up1, attention=attention)
    up3 = DecodeBlock(128, alpha)(block3, up2, attention=attention)
    up4 = DecodeBlock(64, alpha)(block2, up3, attention=attention)
    up5 = DecodeBlock(32, alpha)(block1, up4, attention=attention)

    outputs = Conv3D(n_classes, 1, activation="softmax")(up5)
    return Model(inputs=inputs, outputs=outputs)


# ---------------------------------------------------------------------------
# Sliding-window inference
# ---------------------------------------------------------------------------

def pad_for_tiling(volume, volume_dims, stride):
    """Reflect-pad so the volume is fully covered by whole strides, with at
    least half a patch of padding on each side to avoid edge artefacts."""
    pad_widths = []
    for size, dim, s in zip(volume.shape, volume_dims, stride):
        n_strides = max(int(np.ceil((size - dim) / s)), 0)
        target = n_strides * s + dim
        total_pad = target - size
        half = dim // 2
        before = max(half, total_pad // 2)
        after = max(total_pad - before, half)
        pad_widths.append((before, after))
    return np.pad(volume, pad_widths, mode="reflect"), pad_widths


def hann_window(volume_dims):
    wz, wx, wy = (general_hamming(d, 0.75) for d in volume_dims)
    window = wz[:, None, None] * wx[None, :, None] * wy[None, None, :]
    window /= window.max() + 1e-8
    return window.astype(np.float32)[..., None]  # (Z,X,Y,1)


def predict_volume(model, volume, volume_dims=(64, 64, 64), overlap=(32, 32, 32), n_classes=2):
    """Run the model over overlapping patches of `volume`, blending
    predictions with a Hann window, and return per-voxel class labels."""
    stride = np.array(volume_dims) - np.array(overlap)
    if np.any(stride <= 0):
        raise ValueError("overlap must be smaller than volume_dims on every axis")

    padded, pad_widths = pad_for_tiling(volume, volume_dims, stride)
    window = hann_window(volume_dims)

    sum_probs = np.zeros((*padded.shape, n_classes), dtype=np.float32)
    sum_weight = np.zeros((*padded.shape, 1), dtype=np.float32)

    z_steps = range(0, padded.shape[0] - volume_dims[0] + 1, stride[0])
    x_steps = range(0, padded.shape[1] - volume_dims[1] + 1, stride[1])
    y_steps = range(0, padded.shape[2] - volume_dims[2] + 1, stride[2])

    for z0 in tqdm(z_steps, desc="Inference"):
        for x0 in x_steps:
            for y0 in y_steps:
                z1, x1, y1 = z0 + volume_dims[0], x0 + volume_dims[1], y0 + volume_dims[2]
                patch = padded[z0:z1, x0:x1, y0:y1][None, ..., None]  # (1,Z,X,Y,1)

                pred = model.predict(patch, verbose=0)[0]  # (Z,X,Y,n_classes)

                sum_probs[z0:z1, x0:x1, y0:y1] += pred * window
                sum_weight[z0:z1, x0:x1, y0:y1] += window

    probs = sum_probs / np.maximum(sum_weight, 1e-8)

    # Crop back down to the original (unpadded) volume shape.
    (zb, za), (xb, xa), (yb, ya) = pad_widths
    probs = probs[zb:probs.shape[0] - za, xb:probs.shape[1] - xa, yb:probs.shape[2] - ya]

    return np.argmax(probs, axis=-1).astype(np.uint8)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_dims(values):
    if len(values) == 1:
        return (values[0],) * 3
    if len(values) == 3:
        return tuple(values)
    raise argparse.ArgumentTypeError("expected 1 value (isotropic) or 3 values (z x y)")


def main():
    parser = argparse.ArgumentParser(description="Run tUbeNet inference on a 3D volume.")
    parser.add_argument("--image_path", required=True, help="Path to input tiff volume.")
    parser.add_argument("--model_weights", required=True, help="Path to trained model weights (.h5).")
    parser.add_argument("--output_path", required=True, help="Path to write the predicted labels (tiff).")
    parser.add_argument("--volume_dims", type=int, nargs="+", default=[64, 64, 64],
                         help="Patch size passed to the model. 1 value (isotropic) or 3 values (z x y).")
    parser.add_argument("--overlap", type=int, nargs="+", default=None,
                         help="Overlap between patches. Defaults to half of volume_dims.")
    parser.add_argument("--n_classes", type=int, default=2, help="Number of classes the model predicts.")
    parser.add_argument("--attention", action="store_true", help="Set if the model was built with attention blocks.")
    args = parser.parse_args()

    volume_dims = parse_dims(args.volume_dims)
    overlap = parse_dims(args.overlap) if args.overlap else tuple(d // 2 for d in volume_dims)

    print(f"Loading image from {args.image_path}")
    image = tiff.imread(args.image_path).astype(np.float32)
    image = (image - image.min()) / (image.max() - image.min())

    print("Building model and loading weights")
    model = build_model(volume_dims, n_classes=args.n_classes, attention=args.attention)
    model.load_weights(args.model_weights)

    labels = predict_volume(model, image, volume_dims=volume_dims, overlap=overlap, n_classes=args.n_classes)

    print(f"Writing segmentation to {args.output_path}")
    tiff.imwrite(args.output_path, labels, bigtiff=True)


if __name__ == "__main__":
    main()
