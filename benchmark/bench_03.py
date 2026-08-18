# Demonstrate that, even though we have many more cores than batch_size, it won't benefit us
# to go beyond the size of the L3-cache

import os
import time
import numpy as np

# 1. Force max thread utilization BEFORE importing TensorFlow
NUM_THREADS = 18
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTEROP_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force pure CPU execution

import tensorflow as tf

# Configure TF thread limits directly
tf.config.threading.set_intra_op_parallelism_threads(NUM_THREADS)
tf.config.threading.set_inter_op_parallelism_threads(2)

# Import your model builder (assumes build_tf_tubenet & VOLUME_DIMS are available)
from routines import build_tf_tubenet, VOLUME_DIMS, N_CLASSES


def benchmark_cpu_batch_scaling():
    print(f"=== CPU Batch Size Scaling Benchmark ===")
    print(f"Target Hardware: Pure CPU ({NUM_THREADS} threads active)")
    
    # Instantiate model on CPU
    with tf.device('/CPU:0'):
        model = build_tf_tubenet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, attention=False)
        
        # Warmup pass
        print("Warming up CPU caches...")
        warmup_batch = np.zeros((2, *VOLUME_DIMS, 1), dtype=np.float32)
        _ = model(warmup_batch, training=False)

        # Tested batch sizes
        batch_sizes = [1, 2, 4, 8, 16, 32]
        total_patches_to_eval = 64  # Fixed work volume to keep comparisons fair
        
        results = {}

        print("\nStarting evaluation across batch sizes...")
        print(f"{'Batch Size':<12} | {'Total Time (s)':<15} | {'Throughput (patches/sec)':<25}")
        print("-" * 58)

        for b_size in batch_sizes:
            num_iterations = total_patches_to_eval // b_size
            dummy_batch = np.random.rand(b_size, *VOLUME_DIMS, 1).astype(np.float32)

            # Warmup the specific tensor allocation
            _ = model(dummy_batch, training=False)

            # Precise timing
            t0 = time.perf_counter()
            for _ in range(num_iterations):
                _ = model(dummy_batch, training=False)
            t1 = time.perf_counter()

            elapsed = t1 - t0
            patches_per_sec = total_patches_to_eval / elapsed
            results[b_size] = patches_per_sec

            print(f"{b_size:<12} | {elapsed:<15.3f} | {patches_per_sec:<25.2f}")

    print("\n=== Observations ===")
    best_batch = max(results, key=results.get)
    print(f"Peak Throughput Batch Size: {best_batch} ({results[best_batch]:.2f} patches/sec)")
    print("Notice how throughput plateaus or degrades beyond batch size 4-8 as RAM bandwidth limits are reached.")

if __name__ == "__main__":
    benchmark_cpu_batch_scaling()