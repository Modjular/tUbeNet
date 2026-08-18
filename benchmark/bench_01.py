import os
# Disable TF XLA auto-clustering and cuDNN convolution autotuning
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CUDNN_USE_AUTOTUNE"] = "0"

import time
import zarr
import numpy as np
import tensorflow as tf

from routines import build_tf_tubenet, _segment, N_CLASSES, VOLUME_DIMS

def benchmark_tubenet_devices(img: np.ndarray, weights_path: str):
    """
    Benchmarks tUbeNet inference on CPU vs GPU.
    """
    gpus = tf.config.list_physical_devices('GPU')
    devices = [] # ['/CPU:0']
    if gpus:
        devices.append('/GPU:0')
    else:
        print("Warning: No GPU detected by TensorFlow. Running CPU benchmark only.")

    results = {}

    for device in devices:
        print(f"\n--- Starting Benchmark on {device} ---")
        
        # Force placement on specified device
        with tf.device(device):
            # 1. Instantiate fresh model per device test
            model = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
            model.load_weights(weights_path)
            
            # 2. Warm-up pass (triggers CUDA initialization / Graph compilation)
            dummy_patch = np.zeros((1, *VOLUME_DIMS, 1), dtype=np.float32)
            # _ = model.predict(dummy_patch, verbose=0)
            _ = model(dummy_patch, training=False).numpy()[0] # bypass keras
            
            # 3. End-to-End Pipeline Timing
            start_time = time.perf_counter()
            output = _segment(model, img)
            end_time = time.perf_counter()
            
            elapsed_time = end_time - start_time
            results[device] = elapsed_time
            print(f"Device {device} finished in {elapsed_time:.2f} seconds")

    return results

if __name__ == '__main__':
    weights = '/home/bpekarek/tubenet_gui/models/foundation/foundation.h5'
    # synthetic_vol = np.random.rand(128, 128, 128).astype(np.float32)
    group = zarr.open('/home/bpekarek/tubenet_gui/data/ac481_wb_a01/image.zarr', mode='r')
    img = group['4'][:]

    timing_data = benchmark_tubenet_devices(synthetic_vol, weights)

    print(timing_data)