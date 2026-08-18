# -*- coding: utf-8 -*-
"""
8/5/26 -- Tony
Self-contained, inference-only tUbeNet segmentation.
"""
import numpy as np
from scipy.signal.windows import general_hamming
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.layers import (
    Conv3D, Conv3DTranspose, GroupNormalization, Input, LeakyReLU, MaxPooling3D, concatenate,
)
from tensorflow.keras.models import Model as KerasModel


VOLUME_DIMS = (64, 64, 64)  # sliding-window patch size, matches predict.py's default
OVERLAP = (32, 32, 32)      # half volume_dims, matches predict.py's default
N_CLASSES = 2


# =============================================================================
# TensorFlow/Keras model -- inference-only port of legacy_tf/model.py
# =============================================================================
class AttnBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32, **kwargs):
        super().__init__(**kwargs)
        self.Wq = Conv3D(channels, (3, 3, 3), padding='same')
        self.Wk = Conv3D(channels, (3, 3, 3), padding='same')
        self.map = Conv3D(channels, (1, 1, 1), activation='sigmoid', padding='same')

    def call(self, query, key):
        w_query = self.Wq(query)
        w_key = self.Wk(key)
        dot_prod = tf.matmul(w_query, w_key, transpose_b=True)
        attn_map = self.map(dot_prod)
        return attn_map * query

class EncodeBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32, alpha=0.2, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = Conv3D(channels, (3, 3, 3), activation='linear', padding='same')
        self.conv2 = Conv3D(channels, (3, 3, 3), activation='linear', padding='same')
        self.norm = GroupNormalization(groups=int(channels / 4), axis=4)
        self.lrelu = LeakyReLU(negative_slope=alpha)
        self.pool = MaxPooling3D(pool_size=(2, 2, 2))

    def call(self, x):
        norm1 = self.norm(self.lrelu(self.conv1(x)))
        norm2 = self.norm(self.lrelu(self.conv2(norm1)))
        return self.pool(norm2)

class DecodeBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32, alpha=0.2, **kwargs):
        super().__init__(**kwargs)
        self.transpose = Conv3DTranspose(channels, (2, 2, 2), strides=(2, 2, 2), padding='same')
        self.conv = Conv3D(channels, (3, 3, 3), activation='linear', padding='same')
        self.attn = AttnBlock(channels=channels)
        self.norm = GroupNormalization(groups=int(channels / 4), axis=4)
        self.lrelu = LeakyReLU(negative_slope=alpha)

    def build(self, input_shape):
        # Required: without an explicit override, Keras's automatic build()
        # triggering breaks for a custom layer whose call() takes two
        # positional tensor args (skip, x), leaving sub-layers unbuilt and
        # silently corrupting weight save/load round-trips.
        super().build(input_shape)

    def call(self, skip, x, attention=False):
        attn = self.attn(skip, x) if attention else concatenate([skip, x], axis=4)
        norm1 = self.norm(self.lrelu(self.transpose(attn)))
        norm2 = self.norm(self.lrelu(self.conv(norm1)))
        return norm2

class UBlock(tf.keras.layers.Layer):
    def __init__(self, channels=32, alpha=0.2, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = Conv3D(channels, (3, 3, 3), activation='linear', padding='same')
        self.conv2 = Conv3D(int(channels / 2), (3, 3, 3), activation='linear', padding='same')
        self.norm = GroupNormalization(groups=int(channels / 4), axis=4)
        self.lrelu = LeakyReLU(negative_slope=alpha)

    def call(self, x):
        norm1 = self.norm(self.lrelu(self.conv1(x)))
        return self.lrelu(self.conv2(norm1))

def build_tf_tubenet(n_classes=2, input_dims=(64, 64, 64), alpha=0.2, attention=False):
    """Inference-only TF/Keras tUbeNet. Layer names match
    legacy_tf/model.py's build_model exactly (no encoder_only path), so a
    checkpoint saved via that model's model.save_weights(...) loads here
    unchanged through the returned model's (built-in Keras) load_weights().
    """
    inputs = Input((*input_dims, 1))

    block1 = EncodeBlock(channels=32, alpha=alpha, name='encode1')(inputs)
    block2 = EncodeBlock(channels=64, alpha=alpha, name='encode2')(block1)
    block3 = EncodeBlock(channels=128, alpha=alpha, name='encode3')(block2)
    block4 = EncodeBlock(channels=256, alpha=alpha, name='encode4')(block3)
    block5 = EncodeBlock(channels=512, alpha=alpha, name='encode5')(block4)

    block6 = UBlock(channels=1024, alpha=alpha, name='ubottleneck')(block5)

    upblock1 = DecodeBlock(channels=512, alpha=alpha, name='decode1')(block5, block6, attention=attention)
    upblock2 = DecodeBlock(channels=256, alpha=alpha, name='decode2')(block4, upblock1, attention=attention)
    upblock3 = DecodeBlock(channels=128, alpha=alpha, name='decode3')(block3, upblock2, attention=attention)
    upblock4 = DecodeBlock(channels=64, alpha=alpha, name='decode4')(block2, upblock3, attention=attention)
    upblock5 = DecodeBlock(channels=32, alpha=alpha, name='decode5')(block1, upblock4, attention=attention)

    output = Conv3D(n_classes, (1, 1, 1), activation='softmax', name='classifier')(upblock5)
    return KerasModel(inputs=inputs, outputs=output)


# =============================================================================
# Shared sliding-window inference -- same algorithm as
# tUbeNet_functions.predict_segmentation_dask/auto_pad, re-implemented on
# in-memory numpy (see module docstring); the only framework-specific call
# site is model.predict(...).
# =============================================================================
def _auto_pad(img, volume_dims, stride):
    """Pad a numpy array with reflect padding so it can be fully covered by
    whole strides of `volume_dims`, with padding on each side at least half
    of `volume_dims` (avoids boundary artefacts)."""
    img_shape = np.array(img.shape)
    volume_dims = np.array(volume_dims)

    pad_widths = []
    for shape_i, dim_i, stride_i in zip(img_shape, volume_dims, stride):
        target_size = int(np.ceil((shape_i - dim_i) / stride_i) * stride_i + dim_i)
        total_pad = target_size - shape_i
        half = dim_i // 2
        before = max(half, total_pad // 2)
        after = max(total_pad - before, half)
        pad_widths.append((before, after))

    padded = np.pad(img, pad_widths, mode='reflect')
    return padded, pad_widths


def _sliding_window_predict(model, img: np.ndarray, volume_dims, overlap, n_classes) -> np.ndarray:
    """Sliding-window inference with smooth (Hamming-window) blending, fully
    in-memory. `img` is a (Z,X,Y) float32 array in [0,1]. Returns the
    argmax label volume, same shape as `img`."""
    assert img.ndim == 3, "Expected (Z,X,Y) image"

    stride = np.array(volume_dims, dtype="int32") - np.array(overlap, dtype="int32")
    if np.any(stride < 0):
        raise ValueError("overlap must be less than volume_dims on each axis")

    padded, pad_widths = _auto_pad(img, volume_dims, stride)

    wz, wx, wy = general_hamming(volume_dims[0], 0.75), general_hamming(volume_dims[1], 0.75), general_hamming(volume_dims[2], 0.75)
    w_patch = wz[:, None, None] * wx[None, :, None] * wy[None, None, :]
    w_patch /= (w_patch.max() + 1e-8)
    w_patch = w_patch.astype(np.float32)[..., None]

    sum_arr = np.zeros((*padded.shape, n_classes), dtype=np.float32)
    wsum_arr = np.zeros((*padded.shape, 1), dtype=np.float32)

    windows = np.lib.stride_tricks.sliding_window_view(padded, volume_dims)[::stride[0], ::stride[1], ::stride[2]]
    total_patches = windows.shape[0] * windows.shape[1] * windows.shape[2]

    with tqdm(total=total_patches, desc="Inference", unit="patch") as pbar:
        for zi in range(windows.shape[0]):
            z0, z1 = zi * stride[0], zi * stride[0] + volume_dims[0]
            for xi in range(windows.shape[1]):
                x0, x1 = xi * stride[1], xi * stride[1] + volume_dims[1]
                for yi in range(windows.shape[2]):
                    y0, y1 = yi * stride[2], yi * stride[2] + volume_dims[2]

                    # sliding_window_view yields a read-only, non-contiguous view;
                    # copy to a plain contiguous array before handing to the model.
                    patch = np.ascontiguousarray(windows[zi, xi, yi], dtype=np.float32)
                    patch = patch[None, ..., None]  # (1,Z,X,Y,1)

                    # pred = model.predict(patch, verbose=0)[0]  # (Z,X,Y,C)
                    pred = model(patch, training=False).numpy()[0] # bypass keras

                    sum_arr[z0:z1, x0:x1, y0:y1, :] += pred * w_patch
                    wsum_arr[z0:z1, x0:x1, y0:y1, :] += w_patch
                    pbar.update(1)

    probs = np.where(wsum_arr > 0, sum_arr / np.maximum(wsum_arr, 1e-8), 0.0)
    labels = np.argmax(probs, axis=-1).astype(np.uint8)

    crop = tuple(slice(pad_widths[i][0], padded.shape[i] - pad_widths[i][1]) for i in range(3))
    return labels[crop]


def _segment(model, img: np.ndarray) -> np.ndarray:
    """Shared inference plumbing for segment_with_tubenet/segment_with_tubenet_tf:
    normalise then run the in-memory sliding-window pipeline above."""
    assert img.ndim == 3, f"Expected a (Z,X,Y) volume, got shape {img.shape}"

    # Normalise to [0,1] float32, matching tUbeNet_functions.data_preprocessing
    img = img.astype(np.float32)
    img_min, img_max = img.min(), img.max()
    img = (img - img_min) / (img_max - img_min)

    return _sliding_window_predict(
        model,
        img,
        volume_dims=VOLUME_DIMS,
        overlap=OVERLAP,
        n_classes=N_CLASSES,
    )


# =============================================================================
# Public API
# =============================================================================

def segment_with_tubenet_tf(img: np.ndarray, weights: str) -> np.ndarray:
    """Runs tensorflow implementation of tubenet

    `weights` is a path to a Keras checkpoint (.h5/.weights.h5), not the
    PyTorch (.pt) format segment_with_tubenet expects.
    """
    model = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
    model.load_weights(weights)
    return _segment(model, img)
