import time
import zarr
# from multiprocessing_cpu import segment_with_tubenet
# from multiprocessing_cpu_v2 import segment_with_tubenet
from multiprocessing_cpu_v3 import segment_with_tubenet

if __name__ == '__main__':
    # weights = '/home/bpekarek/tubenet_gui/models/foundation/foundation.h5'
    weights = '/home/bpekarek/tUbeNet/benchmark/tubenet.onnx'
    group = zarr.open('/home/bpekarek/tubenet_gui/data/ac481_wb_a01/image.zarr', mode='r')

    # 0: (1064, 7881, 5894)
    # 4: (66, 492, 368)
    img = group['4'][:] # big enough to need batching, small enough to not take all night

    print(f"Benchmarking with img.shape={img.shape}")
    _start = time.perf_counter()

    segment_with_tubenet(img, weights)

    print(f"Finished in: {time.perf_counter() - _start}")
