# -*- coding: utf-8 -*-
"""
8/5/26 -- Tony
Self-contained, inference-only tUbeNet segmentation.
(Optimized Multiprocessing: CPU Thread Tuning, Batching, and Shared Memory)
"""
import os
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
from scipy.signal.windows import general_hamming
from tqdm import tqdm

# Force TensorFlow to only use CPU BEFORE it initializes, suppress C++ warnings
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

from tensorflow.keras.layers import (
    Conv3D, Conv3DTranspose, GroupNormalization, Input, LeakyReLU, MaxPooling3D, concatenate,
)
from tensorflow.keras.models import Model as KerasModel


VOLUME_DIMS = (64, 64, 64)  # sliding-window patch size, matches predict.py's default
OVERLAP = (32, 32, 32)      # half volume_dims, matches predict.py's default
N_CLASSES = 2
BATCH_SIZE = 4              # Number of patches to process at once per worker


# Globals to hold the model and shared memory link in each worker process
WORKER_MODEL = None
SHARED_PADDED_IMG = None
SHM_LINK = None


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
# Multiprocessing Worker Hooks
# =============================================================================
def init_worker(weights_path, shm_name, img_shape, img_dtype):
    """Initializes the TF model and shared memory link inside each worker."""
    global WORKER_MODEL, SHARED_PADDED_IMG, SHM_LINK
    
    # 1. THREAD TUNING: Prevent thread thrashing by limiting TF to 1-2 threads per worker
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.set_visible_devices([], 'GPU') 
    
    # 2. Load model
    WORKER_MODEL = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
    WORKER_MODEL.load_weights(weights_path)

    # 3. Attach to shared memory (avoids passing massive arrays through IPC)
    SHM_LINK = shared_memory.SharedMemory(name=shm_name)
    SHARED_PADDED_IMG = np.ndarray(img_shape, dtype=img_dtype, buffer=SHM_LINK.buf)


def process_batch(coords_list):
    """Worker task: runs inference on a batch of patches to reduce IPC communication."""
    batch_size = len(coords_list)
    batch_data = np.empty((batch_size, *VOLUME_DIMS, 1), dtype=np.float32)
    
    # Workers read directly from shared memory using just the coordinates
    for i, (z0, z1, x0, x1, y0, y1) in enumerate(coords_list):
        batch_data[i, ..., 0] = SHARED_PADDED_IMG[z0:z1, x0:x1, y0:y1]
        
    # Run inference on the whole batch at once
    preds = WORKER_MODEL(batch_data, training=False).numpy()

    return [(coords_list[i], preds[i]) for i in range(batch_size)]


# =============================================================================
# Shared sliding-window inference
# =============================================================================
def _auto_pad(img, volume_dims, stride):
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


def _sliding_window_predict(weights_path: str, img: np.ndarray, volume_dims, overlap, n_classes) -> np.ndarray:
    """ Where the magic happens

    Previously, the strategy was "One patch at a time, but fully saturate the hardware"
    This strategy is "Multiple patches at a time, saturate a discrete core/thread"


    """
    assert img.ndim == 3, "Expected (Z,X,Y) image"

    stride = np.array(volume_dims, dtype="int32") - np.array(overlap, dtype="int32")
    if np.any(stride < 0):
        raise ValueError("overlap must be less than volume_dims on each axis")

    padded, pad_widths = _auto_pad(img, volume_dims, stride)

    # Calculate hamming window weights
    wz, wx, wy = general_hamming(volume_dims[0], 0.75), general_hamming(volume_dims[1], 0.75), general_hamming(volume_dims[2], 0.75)
    w_patch = wz[:, None, None] * wx[None, :, None] * wy[None, None, :]
    w_patch /= (w_patch.max() + 1e-8)
    w_patch = w_patch.astype(np.float32)[..., None]

    sum_arr = np.zeros((*padded.shape, n_classes), dtype=np.float32)
    wsum_arr = np.zeros((*padded.shape, 1), dtype=np.float32)

    # Calculate total windows for the exact dimensions
    windows = np.lib.stride_tricks.sliding_window_view(padded, volume_dims)[::stride[0], ::stride[1], ::stride[2]]
    
    # 1. Gather all coordinates
    all_coords = []
    for zi in range(windows.shape[0]):
        z0, z1 = zi * stride[0], zi * stride[0] + volume_dims[0]
        for xi in range(windows.shape[1]):
            x0, x1 = xi * stride[1], xi * stride[1] + volume_dims[1]
            for yi in range(windows.shape[2]):
                y0, y1 = yi * stride[2], yi * stride[2] + volume_dims[2]
                all_coords.append((z0, z1, x0, x1, y0, y1))

    # 2. Chunk into batches
    # Cores are not fully saturated with a single patch. However,
    # this starts having diminishing returns around BATCH_SIZEZ=8
    batches = [all_coords[i:i + BATCH_SIZE] for i in range(0, len(all_coords), BATCH_SIZE)]

    # 3. Create Shared Memory for the padded image
    shm = shared_memory.SharedMemory(create=True, size=padded.nbytes)
    try:
        shm_padded = np.ndarray(padded.shape, dtype=padded.dtype, buffer=shm.buf)
        np.copyto(shm_padded, padded) # Copy image data into shared memory once
        
        num_processes = mp.cpu_count()
        print(f"Starting batched inference across {num_processes} processes (CPU only)...")
        
        # 4. Dispatch tasks to the worker pool
        with mp.Pool(
            processes=num_processes,
            initializer=init_worker, 
            initargs=(weights_path, shm.name, padded.shape, padded.dtype),
        ) as pool:
            
            # Map batches to workers
            for results in tqdm(pool.imap_unordered(process_batch, batches), total=len(batches), desc="Inference (Batches)", unit="batch"):
                # Unpack the batch results
                for (coords, pred) in results:
                    z0, z1, x0, x1, y0, y1 = coords
                    sum_arr[z0:z1, x0:x1, y0:y1, :] += pred * w_patch
                    wsum_arr[z0:z1, x0:x1, y0:y1, :] += w_patch

    finally:
        # 5. Clean up shared memory to prevent memory leaks
        shm.close()
        shm.unlink()

    # 6. Finalize and crop
    probs = np.where(wsum_arr > 0, sum_arr / np.maximum(wsum_arr, 1e-8), 0.0)
    labels = np.argmax(probs, axis=-1).astype(np.uint8)

    crop = tuple(slice(pad_widths[i][0], padded.shape[i] - pad_widths[i][1]) for i in range(3))
    return labels[crop]


def _segment(weights_path: str, img: np.ndarray) -> np.ndarray:
    assert img.ndim == 3, f"Expected a (Z,X,Y) volume, got shape {img.shape}"

    # Normalise to [0,1] float32
    img = img.astype(np.float32)
    img_min, img_max = img.min(), img.max()
    img = (img - img_min) / (img_max - img_min)

    return _sliding_window_predict(
        weights_path,
        img,
        volume_dims=VOLUME_DIMS,
        overlap=OVERLAP,
        n_classes=N_CLASSES,
    )


# =============================================================================
# Public API
# =============================================================================

def segment_with_tubenet(img: np.ndarray, weights: str) -> np.ndarray:
    """Runs multiprocessing tensorflow implementation of tubenet

    `weights` is a path to a Keras checkpoint (.h5/.weights.h5).
    """
    return _segment(weights, img)