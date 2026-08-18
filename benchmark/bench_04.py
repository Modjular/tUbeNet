# 20260817 -- Tony
# Compare 3 runs:
# - Brandon's tubenet
# - Original tUbeNet
# - CPU parallelized tUbeNet


import os

# Guard memory before execution
os.environ["TUBENET_STRIP_BUF_GB"] = "4.0"

softmax, label_path = predict_segmentation_dask(
    model=model,
    image_path="/path/to/dataset.zarr/0",  # Must point directly to array/scale level
    out_store="/path/to/output.zarr",
    raw_min=0.0,      # DO NOT OMIT if source is unscaled uint8/uint16
    raw_max=65535.0,  
    volume_dims=(64, 64, 64),
    overlap=(16, 16, 16),
    save_softmax=False,
)

def predict_segmentation_dask(
    model,
    image_path,                 # e.g. "/path/dataset.zarr/0" or "/path/dataset.zarr/image"
    out_store,                  # e.g. "/path/dataset_pred.zarr" (folder will be created)
    volume_dims=(64, 64, 64),   # (Z,Y,X)
    overlap=(16, 16, 16),       # (Z,Y,X) overlap (must be < volume_dims)
    n_classes=2,                # softmax classes produced by model
    export_bigtiff=None,        # e.g. "/path/dataset_pred.tif" to export 3D TIFF (optional)
    preview=False,              # Preview segmentation for every slab of subvolumes processed in the z axis
    batch_size=32,              # Number of patches per model.predict() call
    threshold=0.5,              # Vessel probability threshold for binary labels (lower = more permissive)
    overlay_tiff_path=None,     # Path to original TIFF; when set, export 2-channel OME-TIFF (raw + mask)
    raw_min=None,               # If set with raw_max, rescale image to [0,1] on read (Option C)
    raw_max=None,
    save_softmax=False,         # Persist softmax probabilities for re-thresholding?
                                # Binary (n_classes==2): a 3D (Z,Y,X) float16 volume
                                # holding only the foreground/vessel probability
                                # (1/4 the size of (Z,Y,X,2) float32). Multiclass:
                                # full (Z,Y,X,n_classes) float32. Off by default;
                                # without it, re-thresholding requires rerunning inference.
    spatial_chunks=None,        # Z,Y,X on-disk chunk targets from preprocess metadata
    spatial_shards=None,        # Z,Y,X on-disk shard targets (None = chunk-only)
):
    """
    Sliding-window inference with smooth blending.

    Uses 3D tiling aligned to the output shard grid to keep memory bounded on
    every axis. Instead of a full-volume accumulation buffer (which can exceed
    100 GB for large images), the volume is processed in tiles whose buffer fits
    a RAM budget; each tile owns a disjoint, shard-aligned write region, so every
    shard is written exactly once (no read-modify-write) and memory is
    independent of the total image size. Tile buffers also cover the patches that
    overlap a tile's edges, so the blended output is identical for any tiling and
    any overlap.

    When `raw_min`/`raw_max` are provided (typically from preprocess metadata),
    the image is normalised on read via a lazy dask graph -- no precomputed
    float32 copy on disk is required.
    """
    _configure_tensorflow()

    # Let zarr encode/write the shards of a single write concurrently so each
    # strip's output streams to disk in parallel (uses otherwise-idle CPU/disk).
    # Adapts to the host; zarr's default is 10.
    try:
        zarr.config.set({"async.concurrency": max(10, os.cpu_count() or 10)})
    except Exception:
        pass

    img = da.from_zarr(image_path)
    if img.ndim == 4 and img.shape[-1] == 1:
        img = img[..., 0]
    if img.ndim == 4:
        raise ValueError(
            f"Image is 4D with shape {img.shape}; predict expects (Z,Y,X). "
            f"Re-run preprocess with `-c <channel>` to extract a single channel."
        )
    assert img.ndim == 3, "Expected (Z,Y,X) image"

    if raw_min is not None and raw_max is not None:
        denom = float(raw_max) - float(raw_min)
        if denom <= 0:
            raise ValueError(
                f"Invalid normalization range raw_min={raw_min}, raw_max={raw_max}")
        print(f"Normalising on read: raw [{raw_min}, {raw_max}] -> [0, 1]")
        img = ((img.astype("float32") - float(raw_min)) / denom).clip(0.0, 1.0)
    elif img.dtype != np.float32:
        # Untyped legacy stores: assume already-normalised float32. If not,
        # warn loudly so the user re-preprocesses with the new pipeline.
        print(
            f"WARNING: image dtype is {img.dtype} but no raw_min/raw_max was "
            f"supplied. Predictions may be garbage. Re-preprocess with "
            f"`preprocess_ome_zarr.py` so normalization metadata is stored."
        )
        img = img.astype("float32")

    Z, Y, X = map(int, img.shape)
    if spatial_chunks is not None:
        store_layout = LayoutSpec(
            spatial_chunks=tuple(int(c) for c in spatial_chunks),
            spatial_shards=(tuple(int(s) for s in spatial_shards)
                            if spatial_shards is not None else None),
        )
    else:
        store_layout = LayoutSpec(
            spatial_chunks=tuple(int(c) for c in volume_dims),
            spatial_shards=None,
        )

    stride = np.array(volume_dims, dtype="int32") - np.array(overlap, dtype="int32")

    if any(stride < 0):
        raise ValueError("overlap must be less than volume_dims on each axis")

    def auto_pad(img, volume_dims, stride):
        img_shape = np.array(img.shape)
        volume_dims = np.array(volume_dims)

        pad_widths = []
        new_shape = []

        for shape_i, dim_i, stride_i in zip(img_shape, volume_dims, stride):
            target_size = int(np.ceil((shape_i - dim_i) / stride_i) * stride_i + dim_i)
            total_pad = target_size - shape_i
            half = dim_i // 2
            before = max(half, total_pad // 2)
            # Data occupies [before, before+shape_i) in the padded array, while
            # the patch grid is anchored at 0 with `stride_i`. `after` must be
            # large enough that the last stride-aligned patch that fits fully
            # covers the data tail. Otherwise, when (shape_i - dim_i) % stride_i
            # leaves a remainder > half, the final rows of real data fall past
            # the last patch -- they are never predicted and the writeout indexes
            # past the accumulator (ValueError: broadcast (0,...)). max(., half)
            # keeps far-side blend context. For remainders <= half this reduces
            # to the previous `after` (output unchanged).
            data_end = before + shape_i
            need_last_start = int(
                np.ceil(max(0, data_end - dim_i) / stride_i) * stride_i)
            new_size = max(need_last_start + dim_i, data_end + half)
            after = new_size - data_end
            pad_widths.append((before, after))
            new_shape.append(new_size)

        reflect_ok = all(
            pw[0] <= int(s) - 1 and pw[1] <= int(s) - 1
            for pw, s in zip(pad_widths, img.shape)
        )
        pad_mode = 'reflect' if reflect_ok else 'edge'
        padded = da.pad(img, pad_widths, mode=pad_mode)
        print(f"Padded from {img.shape} to {tuple(new_shape)} using '{pad_mode}' mode")
        return padded, pad_widths

    img, pad_widths = auto_pad(img, volume_dims, stride)
    padded_shape = tuple(int(s) for s in img.shape)
    pZ, pY, pX = padded_shape

    # Hann blending window (shared with the on-screen preview, see window.py)
    vz, vy, vx = volume_dims
    sz, sy, sx = int(stride[0]), int(stride[1]), int(stride[2])
    w_patch = patch_weights(volume_dims)

    # Full patch grid
    z_starts = patch_starts(pZ, vz, sz)
    y_starts = patch_starts(pY, vy, sy)
    x_starts = patch_starts(pX, vx, sx)
    total_patches = len(z_starts) * len(y_starts) * len(x_starts)
    print(f"Patch grid: {len(z_starts)} x {len(y_starts)} x {len(x_starts)} "
          f"= {total_patches} patches")

    # Precomputed per-axis weight profiles for strip_wsum (separability).
    # Because w_patch is built as a separable outer product of 1D Hann
    # windows, sum_{patches} w_patch[...] also factorises:
    #
    #   strip_wsum[z,y,x] = W_z[z] * W_y[y] * W_x[x]
    #
    # where W_d[i] = sum_{s in starts, i-s in [0,vd)} w_d_normed[i-s], with
    # `w_d_normed = w_d_h / w_d_h.max()`. (The /w_patch.max() factor applied
    # to w_patch above is the product of the three per-axis maxima, so
    # dividing each axis by its own max gives the same result.)
    #
    # This lets us replace the per-batch `strip_wsum += w_patch` -- now the
    # dominant CPU cost after the GPU blend -- with one vectorised broadcast
    # multiply per strip. Drops O(n_patches * vz*vy*vx) work to O(pZ*buf_yw*pX).
    _profile_1d = weight_profile
    wz_n, wy_n, wx_n = normalised_axis_windows(volume_dims)
    # Per-axis profiles (Wz/Wy/Wx) are built per tile below: the contributing
    # patch set varies by tile, so a global profile cannot be reused.

    # Output zarr -- created before the main loop so strips can write
    # incrementally rather than buffering the full volume.
    os.makedirs(os.path.dirname(os.path.abspath(out_store)) or ".", exist_ok=True)
    root = zarr.open_group(out_store, mode="w", zarr_format=3)
    labels_group = root.create_group("labels")
    labels = create_array(
            labels_group, "0", (Z, Y, X), store_layout,
            dtype="uint8", sparse=True,
        )
    softmax_group = None
    if save_softmax:
        softmax_group = root.create_group("softmax")
        if n_classes == 2:
            softmax = create_array(
                softmax_group, "0", (Z, Y, X), store_layout,
                dtype="float16", sparse=False,
            )
            print(f"Saving softmax (foreground prob, float16) to "
                  f"'{out_store}/softmax'")
        else:
            sm_shape = (Z, Y, X, n_classes)
            softmax = create_array(
                softmax_group, "0", sm_shape, store_layout,
                dtype="float32", sparse=False,
            )
            print(f"Saving softmax (all {n_classes} classes, float32) to "
                  f"'{out_store}/softmax'")
    else:
        softmax = None
        print("Skipping softmax write (labels only). Pass --save_softmax to keep it.")

    # TF compiled prediction.
    # The Hann blend (`preds * w_patch`) is fused into the prediction step
    # and runs on whatever device TF placed the model on (GPU when available,
    # CPU otherwise). This eliminates a per-batch Python multiply + ~0.5 MB
    # allocation per patch on the host, which was a major contributor to the
    # CPU stall between GPU calls. Falls back to a host-side multiply if TF
    # is unavailable so the function still works on a pure-numpy stack.
    _gpu_blend = False
    try:
        import tensorflow as tf
        w_patch_tf = tf.constant(w_patch, dtype=tf.float32)  # (vz,vy,vx,n_classes)

        @tf.function(jit_compile=True)
        def _predict(patches):
            preds = model(patches, training=False)
            return preds * w_patch_tf  # broadcast over batch dim

        _gpu_blend = True
    except Exception:
        def _predict(patches):
            return model(patches, training=False)

    # ---- 3D shard-grid tiling ----
    # The volume is processed in 3D tiles whose accumulation buffer fits a RAM
    # budget. Each tile owns a DISJOINT write region aligned to the output shard
    # grid (or chunk grid when unsharded) on every axis, so each shard is
    # written exactly once, complete -- never read-modify-written across tiles
    # (the root cause of the writeout stall). A tile's buffer also covers the
    # patches that overlap its write region on all axes (recomputed by the
    # neighbouring tiles), so every written voxel sums ALL of its covering
    # patches: the output is identical for any tiling and any overlap.
    #
    # Tiles grow to span as many shards as the budget allows (fewer tiles ->
    # less halo recompute, fewer writeouts), shrinking the largest axis first to
    # stay compact. Because the buffer is bounded on all three axes, memory is
    # independent of the total image size -- it scales to any volume, chunk or
    # shard shape, and any amount of RAM. Per-buffer budget auto-sizes from
    # available RAM; override with TUBENET_STRIP_BUF_GB=N (GB per buffer).
    extent = (Z, Y, X)
    padded_extent = (pZ, pY, pX)
    pad_before = (pad_widths[0][0], pad_widths[1][0], pad_widths[2][0])
    axis_starts = (z_starts, y_starts, x_starts)
    axis_patch = (vz, vy, vx)
    axis_stride = (sz, sy, sx)
    axis_wnorm = (wz_n, wy_n, wx_n)

    # Write atom per axis: shard if sharded, else chunk.
    chunk_zyx = tuple(max(1, min(int(store_layout.spatial_chunks[a]), extent[a]))
                      for a in range(3))
    if store_layout.spatial_shards is not None:
        shard_zyx = tuple(max(1, min(int(store_layout.spatial_shards[a]),
                                     extent[a])) for a in range(3))
    else:
        shard_zyx = chunk_zyx

    # Halo (rows of overlapping patches) on each side per axis. When the stride
    # divides the patch this is the classic (v - s); otherwise it is larger,
    # which is what makes sub-50% overlaps blend correctly at tile edges.
    halo_zyx = tuple(max(0, math.ceil(axis_patch[a] / axis_stride[a]) - 1)
                     * axis_stride[a] for a in range(3))

    bytes_per_voxel = (n_classes + 1) * 4

    def _available_ram_bytes():
        """Read MemAvailable from /proc/meminfo (Linux). Returns None if unknown."""
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except Exception:
            pass
        return None

    # Decide double-buffering up front: the accumulators are allocated n_bufs
    # times, so the RAM budget below must be divided by n_bufs (otherwise we
    # commit ~2x the target and the host OOM-kills us -- exit 137).
    async_writeout = os.environ.get("TUBENET_NO_ASYNC_WRITEOUT") != "1"
    n_bufs = 2 if async_writeout else 1
    avail = _available_ram_bytes()

    full_image_buf = pZ * pY * pX * bytes_per_voxel
    _env_override = os.environ.get("TUBENET_STRIP_BUF_GB")
    if _env_override:
        _TARGET_BUF_BYTES = int(float(_env_override) * (1024 ** 3))
        _src = f"env TUBENET_STRIP_BUF_GB={_env_override} (per buffer)"
    elif avail is None:
        # Conservative fallback (e.g. macOS, restricted /proc).
        _TARGET_BUF_BYTES = min(4 * (1024 ** 3), full_image_buf)
        _src = "fallback (no /proc/meminfo)"
    else:
        # All accumulator copies combined get <= ~50% of available RAM; the rest
        # absorbs the writeout temp, TF/CUDA host memory, dask slabs and the
        # input page cache. Never larger than the whole padded volume.
        _TARGET_BUF_BYTES = min(full_image_buf, int(avail * 0.5) // n_bufs)
        _src = f"auto (50% of {avail / 1e9:.1f} GB / {n_bufs} buffers)"

    print(f"Strip buffer target: {_TARGET_BUF_BYTES / 1e9:.1f} GB/buffer x "
          f"{n_bufs}  [{_src}]")

    def _tile_buf_bytes(tile_zyx):
        """Padded accumulator bytes for a tile of these sizes incl. halos."""
        prod = bytes_per_voxel
        for a in range(3):
            prod *= min(padded_extent[a], tile_zyx[a] + 2 * halo_zyx[a])
        return prod

    def _snap_down(value, atom):
        """Largest multiple of `atom` that is <= value, at least one atom."""
        return max(atom, (max(1, value) // atom) * atom)

    # Start with a single tile (the whole volume) and shrink the largest axis
    # (in rows) to the next-smaller shard multiple until the buffer fits.
    tile = [extent[a] for a in range(3)]
    while _tile_buf_bytes(tile) > _TARGET_BUF_BYTES:
        reducible = [a for a in range(3) if tile[a] > shard_zyx[a]]
        if not reducible:
            break  # already one shard per axis; can't shrink further
        a = max(reducible, key=lambda i: tile[i])
        new = _snap_down(tile[a] // 2, shard_zyx[a])
        if new >= tile[a]:
            new = max(shard_zyx[a], tile[a] - shard_zyx[a])
        tile[a] = new

    def _axis_tiles(axis, tile_size):
        """Disjoint write bands on `axis`: each entry carries the write range
        (original coords), the padded buffer span covering all overlapping
        patches, the contributing patch starts, and an ownership range used to
        attribute each patch to exactly one tile for progress accounting."""
        ext = extent[axis]
        pext = padded_extent[axis]
        pb = pad_before[axis]
        starts = axis_starts[axis]
        v = axis_patch[axis]
        edges = list(range(0, ext, tile_size))
        if not edges or edges[-1] != ext:
            edges.append(ext)
        n = len(edges) - 1
        own = [0] + [edges[i] + pb for i in range(1, n)] + [pext]
        out = []
        for i in range(n):
            w0, w1 = edges[i], edges[i + 1]
            wp0, wp1 = w0 + pb, w1 + pb
            contrib = [p for p in starts if p < wp1 and p + v > wp0]
            if not contrib:
                # Band lies entirely within padding (degenerate); nearest patch.
                contrib = [min(starts, key=lambda p: abs(p - wp0))]
            b0 = max(0, contrib[0])
            b1 = min(pext, contrib[-1] + v)
            out.append({
                "w0": w0, "w1": w1, "b0": b0, "b1": b1,
                "contrib": contrib, "own0": own[i], "own1": own[i + 1],
            })
        return out

    axis_tiles = [_axis_tiles(a, tile[a]) for a in range(3)]
    ztiles, ytiles, xtiles = axis_tiles
    n_tiles = len(ztiles) * len(ytiles) * len(xtiles)

    alloc_zyx = tuple(max(t["b1"] - t["b0"] for t in axis_tiles[a])
                      for a in range(3))
    est_buf_bytes = alloc_zyx[0] * alloc_zyx[1] * alloc_zyx[2] * bytes_per_voxel

    # Safety: if double-buffering the largest tile would not fit available RAM,
    # drop to single-buffer (synchronous) writeout rather than risk OOM.
    if (async_writeout and n_bufs == 2 and avail is not None
            and 2 * est_buf_bytes > int(avail * 0.7)):
        print(f"  WARNING: double-buffer ({2 * est_buf_bytes / 1e9:.1f} GB) "
              f"exceeds 70% of {avail / 1e9:.1f} GB available; "
              f"falling back to single-buffer sync writeout.", flush=True)
        async_writeout = False
        n_bufs = 1

    # Double-buffered accumulators. While tile N runs on GPU into buffer A,
    # tile N-1's writeout (normalize -> zarr write) drains buffer B in a
    # background thread, hiding the per-tile CPU/IO cost behind GPU work.
    # (`TUBENET_NO_ASYNC_WRITEOUT=1` -> single-buffer synchronous mode.)
    print(f"Tiling: {n_tiles} tiles "
          f"({len(ztiles)}z x {len(ytiles)}y x {len(xtiles)}x), "
          f"tile=({tile[0]},{tile[1]},{tile[2]}) shard={shard_zyx}, "
          f"~{est_buf_bytes / 1e9:.1f} GB/buffer x {n_bufs} "
          f"({'async' if async_writeout else 'sync'} writeout)")

    sum_bufs = [np.empty((*alloc_zyx, n_classes), dtype=np.float32)
                for _ in range(n_bufs)]
    wsum_bufs = [np.empty((*alloc_zyx, 1), dtype=np.float32)
                 for _ in range(n_bufs)]

    def _memory_pressure_ratio():
        """Fraction of total RAM in use (excluding reclaimable cache).
        0.0 = lots free, 1.0 = at the cap. Reads /proc/meminfo."""
        try:
            mem = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key, _, rest = line.partition(":")
                    mem[key.strip()] = int(rest.split()[0]) * 1024
            return 1.0 - (mem["MemAvailable"] / mem["MemTotal"])
        except Exception:
            return 0.0

    _input_cache_evicted = False

    def _maybe_evict_input_cache():
        """Drop the input zarr's page cache once, if memory is tight.

        Tiles write disjoint, shard-aligned regions, so the output store is
        never read back (no read-modify-write); the kernel reclaims clean output
        pages on its own under pressure. We only ever evict the (read-only,
        fully-consumed) input, and only once."""
        nonlocal _input_cache_evicted
        if _input_cache_evicted:
            return
        pressure = _memory_pressure_ratio()
        threshold = float(os.environ.get("TUBENET_PRESSURE_THRESHOLD", "0.75"))
        if pressure <= threshold:
            return
        print(
            f"  memory pressure {pressure:.0%} > {threshold:.0%}, "
            f"evicting input cache (once per run)",
            flush=True,
        )
        try:
            _drop_clean_pages(_input_zarr_dir)
            _input_cache_evicted = True
        except Exception:
            pass

    BATCH_SIZE = batch_size

    # Resolve the input zarr path for page cache eviction.
    _input_zarr_dir = os.path.dirname(os.path.abspath(image_path)) \
        if not os.path.isdir(image_path) else os.path.abspath(image_path)

    def _get_rss_gb():
        """Current process resident memory in GB (Linux only)."""
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / (1024 * 1024)
        except Exception:
            pass
        return -1

    # Single-worker pool so writeouts are serial (avoids zarr write races).
    # The pool exists even in sync mode (n_bufs=1) for code-path uniformity;
    # we just wait on the future immediately after submitting.
    writer_pool = ThreadPoolExecutor(max_workers=1)
    pending_writes = [None] * n_bufs

    # Overlap host scatter-add with the next GPU batch, and prefetch the next
    # Z-slab while the current slab is being batched/predicted.
    scatter_pool = ThreadPoolExecutor(max_workers=1)
    slab_pool = ThreadPoolExecutor(max_workers=1)
    scatter_fut = None

    # Pool that parallelizes the per-tile normalization (float32 accumulator ->
    # softmax/labels) across cores. This step is CPU/memory-bandwidth bound, not
    # I/O bound, and was the writeout bottleneck; numpy releases the GIL on the
    # vectorized ops so threads give real speedup, and the GPU is idle while a
    # tile writes out anyway. Tunable via TUBENET_WRITEOUT_THREADS.
    _n_norm_threads = int(os.environ.get(
        "TUBENET_WRITEOUT_THREADS", max(2, min(8, os.cpu_count() or 4))))
    norm_pool = ThreadPoolExecutor(max_workers=_n_norm_threads)

    def _load_slab(z0, z1, by0, by1, bx0, bx1):
        return img[z0:z1, by0:by1, bx0:bx1].compute()

    def _scatter_batch(preds, placements, sum_buf, lz0, lz1):
        for b, (ly, lx) in enumerate(placements):
            contrib = preds[b] if _gpu_blend else preds[b] * w_patch
            sum_buf[lz0:lz1, ly:ly + vy, lx:lx + vx, :] += contrib

    # Holds the live tqdm bar so the async writer can report tile status on the
    # same overwriting line (set below, inside the `with tqdm(...)` block).
    progress = {"pbar": None}

    def _writeout_tile(buf_idx, region, buf_origin, tile_i):
        """Background writer: normalize this tile's accumulator over its disjoint
        write region and write it. The region is aligned to the output shard grid
        on every axis, so each shard it touches is written exactly once (zarr
        encodes them concurrently) -- no read-modify-write across tiles."""
        bz0, bz1, by0, by1, bx0, bx1 = region
        ofz, ofy, ofx = buf_origin
        t_writeout = time.time()
        ss = sum_bufs[buf_idx]
        sw = wsum_bufs[buf_idx]
        cz0 = bz0 + pad_before[0] - ofz
        cy0 = by0 + pad_before[1] - ofy
        cx0 = bx0 + pad_before[2] - ofx
        oz, oy, ox = bz1 - bz0, by1 - by0, bx1 - bx0

        # Assemble the tile in output dtype (uint8 / float16 -- much smaller than
        # the float32 accumulator). This normalization is the writeout's real
        # cost (CPU/memory-bandwidth bound, not I/O), so it runs in bounded Z
        # sub-steps dispatched across `norm_pool` threads. For the binary case we
        # compute ONLY the foreground channel (the background is never used),
        # halving the work.
        lbl_out = np.empty((oz, oy, ox), dtype=np.uint8)
        binary = (n_classes == 2)
        sm_out = None
        if softmax is not None:
            sm_out = (np.empty((oz, oy, ox), dtype=np.float16)
                      if softmax.ndim == 3 else
                      np.empty((oz, oy, ox, n_classes), dtype=np.float32))

        def _normalize_slab(zz, ze):
            s_sum = ss[cz0 + zz:cz0 + ze, cy0:cy0 + oy, cx0:cx0 + ox, :]
            s_w = sw[cz0 + zz:cz0 + ze, cy0:cy0 + oy, cx0:cx0 + ox, 0]
            mask = s_w > 0
            denom = np.maximum(s_w, 1e-8)
            if binary:
                fg = np.where(mask, s_sum[..., 1] / denom, 0.0)
                if sm_out is not None:
                    sm_out[zz:ze] = fg.astype(np.float16)
                lbl_out[zz:ze] = (fg > threshold).astype(np.uint8)
            else:
                probs = np.where(mask[..., None], s_sum / denom[..., None], 0.0)
                if sm_out is not None:
                    sm_out[zz:ze] = probs
                lbl_out[zz:ze] = np.argmax(probs, axis=-1).astype(np.uint8)

        norm_z = min(16, oz)
        norm_futs = [norm_pool.submit(_normalize_slab, zz, min(zz + norm_z, oz))
                     for zz in range(0, oz, norm_z)]
        for fut in norm_futs:
            fut.result()  # propagate exceptions, wait for all slabs

        labels[bz0:bz1, by0:by1, bx0:bx1] = lbl_out
        if sm_out is not None:
            if softmax.ndim == 3:
                softmax[bz0:bz1, by0:by1, bx0:bx1] = sm_out
            else:
                softmax[bz0:bz1, by0:by1, bx0:bx1, :] = sm_out
        del lbl_out, sm_out
        _maybe_evict_input_cache()
        elapsed = time.time() - t_writeout
        pbar = progress["pbar"]
        if pbar is not None:
            pbar.set_postfix_str(
                f"writeout {tile_i + 1}/{n_tiles}: {elapsed:.1f}s",
                refresh=True)

    tile_list = [(zt, yt, xt)
                 for zt in ztiles for yt in ytiles for xt in xtiles]

    with progress_bar(total=total_patches, desc="Inference", unit="patch") as pbar:
        progress["pbar"] = pbar
        for tile_i, (zt, yt, xt) in enumerate(tile_list):
            bz0, bz1 = zt["b0"], zt["b1"]
            by0, by1 = yt["b0"], yt["b1"]
            bx0, bx1 = xt["b0"], xt["b1"]
            bzw, byw, bxw = bz1 - bz0, by1 - by0, bx1 - bx0

            # Wait for the writer that previously used this buffer slot.
            # In async mode (n_bufs=2) this is tile N-2; in sync mode (n_bufs=1)
            # it is tile N-1 (identical to fully synchronous writeout).
            buf_idx = tile_i % n_bufs
            if pending_writes[buf_idx] is not None:
                pending_writes[buf_idx].result()  # propagates exceptions
                pending_writes[buf_idx] = None

            sum_buf = sum_bufs[buf_idx]
            wsum_buf = wsum_bufs[buf_idx]
            sum_buf[:bzw, :byw, :bxw, :] = 0

            # Fill wsum analytically from the separable 1D Hann profiles for the
            # patches contributing to this tile (offsets relative to the buffer
            # origin). One broadcast multiply instead of per-batch accumulation.
            Wz_b = _profile_1d(wz_n, [z - bz0 for z in zt["contrib"]], bzw, vz)
            Wy_b = _profile_1d(wy_n, [y - by0 for y in yt["contrib"]], byw, vy)
            Wx_b = _profile_1d(wx_n, [x - bx0 for x in xt["contrib"]], bxw, vx)
            wsum_buf[:bzw, :byw, :bxw, 0] = \
                Wz_b[:, None, None] * Wy_b[None, :, None]
            wsum_buf[:bzw, :byw, :bxw, 0] *= Wx_b[None, None, :]

            zc, yc, xc = zt["contrib"], yt["contrib"], xt["contrib"]
            for zi, z0 in enumerate(zc):
                z1 = z0 + vz
                if zi == 0:
                    slab_fut = slab_pool.submit(
                        _load_slab, z0, z1, by0, by1, bx0, bx1)
                slab = slab_fut.result()
                if zi + 1 < len(zc):
                    nz0 = zc[zi + 1]
                    slab_fut = slab_pool.submit(
                        _load_slab, nz0, nz0 + vz, by0, by1, bx0, bx1)

                if tile_i == 0 and zi == 0:
                    print(f"Z-slab per tile: {slab.shape}, "
                          f"{slab.nbytes / 1e9:.2f} GB", flush=True)

                lz0 = z0 - bz0
                z_owned = zt["own0"] <= z0 < zt["own1"]
                for y0 in yc:
                    ly = y0 - by0
                    yz_owned = z_owned and (yt["own0"] <= y0 < yt["own1"])

                    for xi_s in range(0, len(xc), BATCH_SIZE):
                        xi_e = min(xi_s + BATCH_SIZE, len(xc))
                        blen = xi_e - xi_s

                        batch = np.empty(
                            (blen, vz, vy, vx, 1), dtype=np.float32)
                        placements = []
                        owned_in_batch = 0
                        for b, xi in enumerate(range(xi_s, xi_e)):
                            x0 = xc[xi]
                            lx = x0 - bx0
                            batch[b, ..., 0] = slab[:, ly:ly + vy, lx:lx + vx]
                            placements.append((ly, lx))
                            if yz_owned and xt["own0"] <= x0 < xt["own1"]:
                                owned_in_batch += 1

                        # preds is already Hann-weighted on-device when
                        # _gpu_blend is True. wsum is filled analytically per
                        # tile, so no per-batch weight accumulation is needed.
                        preds = _predict(batch).numpy()

                        # Scatter batch N-1 on a worker while batch N+1 runs
                        # on the GPU (started at the top of the next iter).
                        if scatter_fut is not None:
                            scatter_fut.result()
                        scatter_fut = scatter_pool.submit(
                            _scatter_batch, preds, placements, sum_buf,
                            lz0, lz0 + vz)

                        if owned_in_batch:
                            pbar.update(owned_in_batch)

                del slab

            if scatter_fut is not None:
                scatter_fut.result()
                scatter_fut = None

            # ---- Hand tile writeout to the background worker ----
            # In async mode the next tile's GPU pass starts immediately using
            # the other buffer while this tile's normalise+write runs in
            # parallel. In sync mode we block on the future before continuing.
            region = (zt["w0"], zt["w1"], yt["w0"], yt["w1"], xt["w0"], xt["w1"])
            pending_writes[buf_idx] = writer_pool.submit(
                _writeout_tile, buf_idx, region, (bz0, by0, bx0), tile_i,
            )
            if not async_writeout:
                pending_writes[buf_idx].result()
                pending_writes[buf_idx] = None

            if tile_i % 10 == 0 or tile_i == n_tiles - 1:
                rss = _get_rss_gb()
                print(f"[tile {tile_i+1}/{n_tiles}] "
                      f"RSS: {rss:.1f} GB" if rss > 0 else
                      f"[tile {tile_i+1}/{n_tiles}] done",
                      flush=True)

    # Drain any in-flight writeouts so the labels array is complete before
    # the pyramid build reads from it.
    for f in pending_writes:
        if f is not None:
            f.result()
    writer_pool.shutdown(wait=True)
    scatter_pool.shutdown(wait=True)
    slab_pool.shutdown(wait=True)
    norm_pool.shutdown(wait=True)
    del sum_bufs, wsum_bufs
    gc.collect()

    return softmax, os.path.join(out_store, "segmentation")
