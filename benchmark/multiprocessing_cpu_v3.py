# -*- coding: utf-8 -*-
"""
8/5/26 -- Tony
Self-contained, inference-only tUbeNet segmentation.
(Optimized Multiprocessing: CPU Thread Tuning, Batching, Shared Memory, and ONNX)
"""
import os
import numpy as np
import onnxruntime as ort
import multiprocessing as mp
from tqdm import tqdm
from multiprocessing import shared_memory
from scipy.signal.windows import general_hamming

# Suppress ONNX/C++ warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

VOLUME_DIMS = (64, 64, 64)  # sliding-window patch size, matches predict.py's default
OVERLAP = (32, 32, 32)      # half volume_dims, matches predict.py's default
N_CLASSES = 2
BATCH_SIZE = 4              # Tuned for optimal CPU cache hits


# Globals to hold the model, shared memory link, and weights in each worker process
WORKER_SESSION = None
INPUT_NAME = None
SHARED_PADDED_IMG = None
SHM_LINK = None
W_PATCH = None


# =============================================================================
# Multiprocessing Worker Hooks
# =============================================================================

def init_worker(onnx_path, shm_name, img_shape, img_dtype, w_patch):
    """Initializes the ONNX runtime and shared memory link inside each worker."""
    global WORKER_SESSION, INPUT_NAME, SHARED_PADDED_IMG, SHM_LINK, W_PATCH
    
    # 1. Store the hamming window weights globally in the worker
    W_PATCH = w_patch

    # 2. THREAD TUNING: ONNX lets us strictly control thread pools
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    # 3. Load the ONNX model
    WORKER_SESSION = ort.InferenceSession(
        onnx_path, 
        sess_options=sess_options, 
        providers=['CPUExecutionProvider']
    )
    INPUT_NAME = WORKER_SESSION.get_inputs()[0].name
    
    # 4. Attach to shared memory
    SHM_LINK = shared_memory.SharedMemory(name=shm_name)
    SHARED_PADDED_IMG = np.ndarray(img_shape, dtype=img_dtype, buffer=SHM_LINK.buf)

def process_batch(coords_list):
    """Worker task: runs inference using ONNX Runtime and applies Hamming weights."""
    batch_size = len(coords_list)
    batch_data = np.empty((batch_size, *VOLUME_DIMS, 1), dtype=np.float32)
    
    # Extract patches directly from shared memory
    for i, (z0, z1, x0, x1, y0, y1) in enumerate(coords_list):
        batch_data[i, ..., 0] = SHARED_PADDED_IMG[z0:z1, x0:x1, y0:y1]
        
    # Run ONNX inference
    preds = WORKER_SESSION.run(None, {INPUT_NAME: batch_data})[0]
    
    # Multiply by hamming window BEFORE returning to save the main thread from doing it
    return [(coords_list[i], preds[i] * W_PATCH) for i in range(batch_size)]


# =============================================================================
# Shared sliding-window inference
# =============================================================================
def _auto_pad(img, volume_dims, stride):
    """Add reflect padding to image, evenly distributed on each side"""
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

    # 1. Gather all coordinates mathematically (no need for sliding_window_view)
    all_coords = []
    for z0 in range(0, padded.shape[0] - volume_dims[0] + 1, stride[0]):
        for x0 in range(0, padded.shape[1] - volume_dims[1] + 1, stride[1]):
            for y0 in range(0, padded.shape[2] - volume_dims[2] + 1, stride[2]):
                all_coords.append((z0, z0 + volume_dims[0], 
                                   x0, x0 + volume_dims[1], 
                                   y0, y0 + volume_dims[2]))

    # 2. Chunk into batches
    batches = [all_coords[i:i + BATCH_SIZE] for i in range(0, len(all_coords), BATCH_SIZE)]

    # 3. Create Shared Memory for the padded image
    shm = shared_memory.SharedMemory(create=True, size=padded.nbytes)
    try:
        shm_padded = np.ndarray(padded.shape, dtype=padded.dtype, buffer=shm.buf)
        np.copyto(shm_padded, padded) 
        
        num_processes = mp.cpu_count()
        print(f"Starting {len(batches)}x{BATCH_SIZE} batches over {num_processes} processes (ONNX CPU)...")
        
        # 4. Dispatch tasks to the worker pool (passing w_patch here)
        with mp.Pool(
            processes=num_processes,
            initializer=init_worker, 
            initargs=(weights_path, shm.name, padded.shape, padded.dtype, w_patch),
        ) as pool:
            
            # Map batches to workers
            for results in tqdm(pool.imap_unordered(process_batch, batches), total=len(batches), desc="Inference", unit="batch"):
                # Unpack the batch results
                for (coords, pred_weighted) in results:
                    z0, z1, x0, x1, y0, y1 = coords
                    sum_arr[z0:z1, x0:x1, y0:y1, :] += pred_weighted # Math is already done!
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
    """Runs multiprocessing ONNX implementation of tubenet

    `weights` is a path to the exported .onnx model.
    """
    return _segment(weights, img)