import numpy as np
import zarr

group = zarr.open("/home/bpekarek/tubenet_gui/data/ac481_wb_a01/image.zarr")
dataset = group["0"]

# 1. Define slices
full_shape = dataset.shape
dtype_bytes = np.dtype(dataset.dtype).itemsize

target_bytes = 8 * (1024**3) # 8GB
target_voxels = target_bytes // dtype_bytes
scale_factor = (target_voxels / np.prod(full_shape)) ** (1 / 3)

crop_shape = [int(dim * scale_factor) for dim in full_shape]
center = [dim // 2 for dim in full_shape]

slices = tuple(
    slice(c - (cs // 2), c + (cs - cs // 2))
    for c, cs in zip(center, crop_shape)
)

crop_data = dataset[slices]
output_path = "/home/bpekarek/tUbeNet/benchmark/data/ac481_wb_a01__crop_8GB.zarr"

z = zarr.create_array(
    output_path,
    shape=crop_data.shape,
    dtype=crop_data.dtype,
    chunks=dataset.chunks,
    overwrite=True
)

z[:] = crop_data
