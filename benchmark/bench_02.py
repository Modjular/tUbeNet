import os
# Disable TF XLA auto-clustering and cuDNN convolution autotuning
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CUDNN_USE_AUTOTUNE"] = "0"

# Force max thread utilization BEFORE importing TensorFlow
NUM_THREADS = 1
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTEROP_THREADS"] = "2"
# os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force pure CPU execution

import time
import zarr
import numpy as np
import tensorflow as tf
from scipy.signal.windows import general_hamming

from routines import build_tf_tubenet, _segment, _auto_pad, N_CLASSES, VOLUME_DIMS, OVERLAP


def predict_batched(model, img: np.ndarray, volume_dims, overlap, n_classes, batch_size=16):
    """Batched sliding-window predictor using vectorized patch extraction."""
    stride = np.array(volume_dims, dtype="int32") - np.array(overlap, dtype="int32")
    padded, pad_widths = _auto_pad(img, volume_dims, stride)

    # 1. Pre-compute Hamming window
    wz = general_hamming(volume_dims[0], 0.75)
    wx = general_hamming(volume_dims[1], 0.75)
    wy = general_hamming(volume_dims[2], 0.75)
    w_patch = (wz[:, None, None] * wx[None, :, None] * wy[None, None, :]).astype(np.float32)
    w_patch /= (w_patch.max() + 1e-8)
    w_patch = w_patch[..., None]

    # 2. Extract windows and gather grid positions
    windows = np.lib.stride_tricks.sliding_window_view(padded, volume_dims)[::stride[0], ::stride[1], ::stride[2]]
    nz, nx, ny = windows.shape[:3]

    patches = []
    coords = []
    for zi in range(nz):
        z0 = zi * stride[0]
        for xi in range(nx):
            x0 = xi * stride[1]
            for yi in range(ny):
                y0 = yi * stride[2]
                patches.append(windows[zi, xi, yi])
                coords.append((z0, x0, y0))

    patches = np.stack(patches, axis=0)[..., None].astype(np.float32)  # Shape: (N, Z, X, Y, 1)

    sum_arr = np.zeros((*padded.shape, n_classes), dtype=np.float32)
    wsum_arr = np.zeros((*padded.shape, 1), dtype=np.float32)

    # 3. Process patches in batches
    num_patches = len(patches)
    for i in range(0, num_patches, batch_size):
        batch_patches = patches[i:i + batch_size]
        batch_coords = coords[i:i + batch_size]

        # Direct tf.function invocation (bypasses Keras model.predict overhead)
        preds = model(batch_patches, training=False).numpy()  # Shape: (B, Z, X, Y, C)

        for j, (z0, x0, y0) in enumerate(batch_coords):
            z1, x1, y1 = z0 + volume_dims[0], x0 + volume_dims[1], y0 + volume_dims[2]
            sum_arr[z0:z1, x0:x1, y0:y1, :] += preds[j] * w_patch
            wsum_arr[z0:z1, x0:x1, y0:y1, :] += w_patch

    # 4. Normalize and crop
    probs = np.where(wsum_arr > 0, sum_arr / np.maximum(wsum_arr, 1e-8), 0.0)
    labels = np.argmax(probs, axis=-1).astype(np.uint8)
    crop = tuple(slice(pad_widths[k][0], padded.shape[k] - pad_widths[k][1]) for k in range(3))
    return labels[crop]


def run_benchmark(img, weights_path, batch_size_gpu=16, batch_size_cpu=4):
    """Executes throughput comparison."""
    results = {}

    # --- GPU BENCHMARK ---
    print("GPU")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        with tf.device('/GPU:0'):
            model = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
            model.load_weights(weights_path)
            
            # Warmup
            dummy = np.zeros((batch_size_gpu, *VOLUME_DIMS, 1), dtype=np.float32)
            _ = model(dummy, training=False)

            t0 = time.perf_counter()
            _ = predict_batched(model, img, VOLUME_DIMS, OVERLAP, N_CLASSES, batch_size=batch_size_gpu)
            results[f'GPU:batch_size={batch_size_gpu}'] = time.perf_counter() - t0

    # --- CPU BENCHMARK ---
    print("CPU")
    with tf.device('/CPU:0'):
        model = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
        model.load_weights(weights_path)

        # Warmup
        dummy = np.zeros((batch_size_cpu, *VOLUME_DIMS, 1), dtype=np.float32)
        _ = model(dummy, training=False)

        t0 = time.perf_counter()
        _ = predict_batched(model, img, VOLUME_DIMS, OVERLAP, N_CLASSES, batch_size=batch_size_cpu)
        results[f'CPU:batch_size={batch_size_cpu}'] = time.perf_counter() - t0

    return results


if __name__ == '__main__':
    weights = '/home/bpekarek/tubenet_gui/models/foundation/foundation.h5'
    # synthetic_vol = np.random.rand(128, 128, 128).astype(np.float32)
    group = zarr.open('/home/bpekarek/tubenet_gui/data/ac481_wb_a01/image.zarr', mode='r')

    # 0: (1064, 7881, 5894)
    # 4: (66, 492, 368)
    img = group['4'][:] # big enough to need batching, small enough to not take all night
    print(f"Benchmarking with img.shape={img.shape}")

    timing_data = run_benchmark(img, weights)

    print(timing_data)