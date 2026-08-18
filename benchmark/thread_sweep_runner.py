"""
thread_sweep_runner.py

Runs ONE CPU benchmark at a fixed intra-op thread count, in its own
process, and reports a breakdown of where the time actually goes:
  - patch extraction / windowing   (numpy, single-threaded, TF has no say)
  - model inference                (TensorFlow -- this is what the thread
                                     count actually controls)
  - accumulation into the output volume (numpy, single-threaded)
  - postprocess (argmax + crop)    (numpy, single-threaded)

Run as a fresh subprocess per thread count on purpose: TF's thread pools
are configured once per process and (depending on TF version) either
silently ignore later changes or raise if you try to reconfigure after
any op has run. A subprocess per setting guarantees a clean init every
time, instead of trusting that env-var changes actually took effect.

Usage:
    python thread_sweep_runner.py <num_threads> <batch_size> <zarr_group_path> <array_key> <weights_path>

Prints exactly one line starting with "RESULT_JSON:" to stdout containing
the timing breakdown as JSON. Everything else (TF's log spam) goes to
stderr so the driver can parse stdout cleanly.
"""
import os
import sys
import json

NUM_THREADS = int(sys.argv[1])
BATCH_SIZE = int(sys.argv[2])
ZARR_GROUP_PATH = sys.argv[3]
ARRAY_KEY = sys.argv[4]
WEIGHTS_PATH = sys.argv[5]

# All of this MUST happen before `import tensorflow`.
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CUDNN_USE_AUTOTUNE"] = "0"
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(NUM_THREADS)
# Pinned to 1: your model is a sequential stack of conv layers, so there's
# essentially no independent-op parallelism for inter-op threads to
# exploit. Pinning it removes inter-op as a confound so intra-op is the
# only thing changing across the sweep.
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
# Force CPU unambiguously -- don't rely on a `with tf.device('/CPU:0')`
# block alone when a GPU is physically present in the machine.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import time
import zarr
import numpy as np
import tensorflow as tf
from scipy.signal.windows import general_hamming

# Belt-and-suspenders: set programmatically too. This will raise loudly
# if TF somehow already initialized its thread pools before this point,
# which is exactly the failure mode we want to catch rather than silently
# benchmark the wrong thread count.
tf.config.threading.set_intra_op_parallelism_threads(NUM_THREADS)
tf.config.threading.set_inter_op_parallelism_threads(1)

from routines import build_tf_tubenet, _auto_pad, N_CLASSES, VOLUME_DIMS, OVERLAP


def predict_batched_timed(model, img, volume_dims, overlap, n_classes, batch_size):
    timings = {}

    t0 = time.perf_counter()
    stride = np.array(volume_dims, dtype="int32") - np.array(overlap, dtype="int32")
    padded, pad_widths = _auto_pad(img, volume_dims, stride)

    wz = general_hamming(volume_dims[0], 0.75)
    wx = general_hamming(volume_dims[1], 0.75)
    wy = general_hamming(volume_dims[2], 0.75)
    w_patch = (wz[:, None, None] * wx[None, :, None] * wy[None, None, :]).astype(np.float32)
    w_patch /= (w_patch.max() + 1e-8)
    w_patch = w_patch[..., None]

    windows = np.lib.stride_tricks.sliding_window_view(padded, volume_dims)[::stride[0], ::stride[1], ::stride[2]]
    nz, nx, ny = windows.shape[:3]

    patches, coords = [], []
    for zi in range(nz):
        z0 = zi * stride[0]
        for xi in range(nx):
            x0 = xi * stride[1]
            for yi in range(ny):
                y0 = yi * stride[2]
                patches.append(windows[zi, xi, yi])
                coords.append((z0, x0, y0))

    patches = np.stack(patches, axis=0)[..., None].astype(np.float32)
    timings["patch_extraction_s"] = time.perf_counter() - t0
    timings["num_patches"] = len(patches)

    sum_arr = np.zeros((*padded.shape, n_classes), dtype=np.float32)
    wsum_arr = np.zeros((*padded.shape, 1), dtype=np.float32)

    inference_time = 0.0
    accumulation_time = 0.0
    num_patches = len(patches)
    for i in range(0, num_patches, batch_size):
        batch_patches = patches[i:i + batch_size]
        batch_coords = coords[i:i + batch_size]

        t_inf = time.perf_counter()
        preds = model(batch_patches, training=False).numpy()
        inference_time += time.perf_counter() - t_inf

        t_acc = time.perf_counter()
        for j, (z0, x0, y0) in enumerate(batch_coords):
            z1, x1, y1 = z0 + volume_dims[0], x0 + volume_dims[1], y0 + volume_dims[2]
            sum_arr[z0:z1, x0:x1, y0:y1, :] += preds[j] * w_patch
            wsum_arr[z0:z1, x0:x1, y0:y1, :] += w_patch
        accumulation_time += time.perf_counter() - t_acc

    timings["inference_s"] = inference_time
    timings["accumulation_s"] = accumulation_time

    t_post = time.perf_counter()
    probs = np.where(wsum_arr > 0, sum_arr / np.maximum(wsum_arr, 1e-8), 0.0)
    labels = np.argmax(probs, axis=-1).astype(np.uint8)
    crop = tuple(slice(pad_widths[k][0], padded.shape[k] - pad_widths[k][1]) for k in range(3))
    _ = labels[crop]
    timings["postprocess_s"] = time.perf_counter() - t_post

    return timings


def main():
    group = zarr.open(ZARR_GROUP_PATH, mode='r')
    img = group[ARRAY_KEY][:]

    with tf.device('/CPU:0'):
        model = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
        model.load_weights(WEIGHTS_PATH)

        dummy = np.zeros((BATCH_SIZE, *VOLUME_DIMS, 1), dtype=np.float32)
        _ = model(dummy, training=False)  # warmup / graph trace, not timed

        t0 = time.perf_counter()
        timings = predict_batched_timed(model, img, VOLUME_DIMS, OVERLAP, N_CLASSES, BATCH_SIZE)
        total = time.perf_counter() - t0

    result = {"threads": NUM_THREADS, "batch_size": BATCH_SIZE, "total_s": total, **timings}
    print("RESULT_JSON:" + json.dumps(result))


if __name__ == "__main__":
    main()
