"""Behavioural tests for tUbeNet_classes.VesselPatchDataset, the PyTorch
implementation replacing the archived Keras `DataGenerator` (see legacy_tf/
and the tf-keras-final git tag).

Per the migration plan, this does NOT chase bit-exact RNG-call-order parity
with the original Keras Sequence (random/np.random streams interleave
differently between the two implementations even given the same seed, so
that would be fragile and low-value). Instead this verifies:
  - shape/dtype parity of the (deliberately layout-changed) output
  - the __len__ formula is unchanged
  - the defining sampling *behaviours* -- exclude_region avoidance and
    foreground-biased retry -- still hold, via deterministic-seed spot checks
    on small synthetic data with a known, manufactured layout.
"""
import random

import dask.array as da
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tUbeNet_classes import DataDir, VesselPatchDataset


def _write_zarr(tmp_path, name, array):
    path = str(tmp_path / name)
    da.from_array(array, chunks=array.shape).to_zarr(path)
    return path


def _make_data_dir(tmp_path, image, labels, exclude_region=(None, None, None)):
    image_path = _write_zarr(tmp_path, "image.zarr", image)
    label_path = _write_zarr(tmp_path, "labels.zarr", labels)
    return DataDir(
        list_IDs=["ds0"],
        image_dims=[image.shape],
        image_filenames=[image_path],
        label_filenames=[label_path],
        data_type=["float32"],
        exclude_region=[exclude_region],
    )


# ---------------------------------------------------------------------------
# __len__ formula
# ---------------------------------------------------------------------------
def test_len_matches_original_formula(tmp_path):
    image = np.zeros((16, 16, 16), dtype=np.float32)
    labels = np.zeros((16, 16, 16), dtype=np.int16)
    data_dir = _make_data_dir(tmp_path, image, labels)

    ds = VesselPatchDataset(data_dir, batch_size=2, volume_dims=(4, 4, 4), n_classes=2)

    expected = int(np.floor(np.prod((16, 16, 16)) / np.prod((4, 4, 4))))
    assert len(ds) == expected


# ---------------------------------------------------------------------------
# Output shape / dtype (deliberate channels-first layout change)
# ---------------------------------------------------------------------------
def test_getitem_output_shape_dtype(tmp_path):
    image = np.random.rand(16, 16, 16).astype(np.float32)
    labels = np.random.randint(0, 2, size=(16, 16, 16)).astype(np.int16)
    data_dir = _make_data_dir(tmp_path, image, labels)

    batch_size, volume_dims, n_classes = 3, (4, 4, 4), 2
    ds = VesselPatchDataset(data_dir, batch_size=batch_size, volume_dims=volume_dims, n_classes=n_classes)

    X, y = ds[0]
    assert X.shape == (batch_size, 1, *volume_dims)
    assert X.dtype == torch.float32
    assert y.shape == (batch_size, n_classes, *volume_dims)
    assert y.dtype == torch.float32

    # one-hot: channel axis (dim=1) sums to 1 at every voxel
    np.testing.assert_allclose(y.sum(dim=1).numpy(), np.ones((batch_size, *volume_dims)))


# ---------------------------------------------------------------------------
# exclude_region avoidance
# ---------------------------------------------------------------------------
def test_random_coordinates_never_lands_in_excluded_region(tmp_path):
    image = np.zeros((16, 16, 16), dtype=np.float32)
    labels = np.zeros((16, 16, 16), dtype=np.int16)
    # Exclude almost the entire valid range on axis 0 (Z), leaving only a
    # narrow escape window, to force the retry loop to actually engage
    # rather than trivially succeeding on the first draw.
    exclude_region = ((0, 10), None, None)
    data_dir = _make_data_dir(tmp_path, image, labels, exclude_region=exclude_region)
    volume_dims = (4, 4, 4)
    ds = VesselPatchDataset(data_dir, batch_size=1, volume_dims=volume_dims, n_classes=2)

    random.seed(42)
    exclude = range(exclude_region[0][0] - volume_dims[0], exclude_region[0][1])
    saw_a_retry_case = False
    for _ in range(200):
        coords = ds.random_coordinates(image.shape, exclude_region)
        if coords[0] in exclude:
            saw_a_retry_case = True
        assert coords[0] not in exclude, "returned coordinate falls inside the excluded region"

    # With exclude covering z in [-4,10) out of a valid draw range [0,12], a
    # bug that skipped the retry loop entirely would show up as coords
    # landing in the excluded range; the assert above already catches that.
    # This just documents that the excluded range is large enough that the
    # test is actually exercising a meaningful constraint.
    assert exclude.start < exclude.stop


# ---------------------------------------------------------------------------
# foreground-biased retry
# ---------------------------------------------------------------------------
def test_data_generation_retries_towards_foreground(tmp_path):
    # image=16^3, volume_dims=4^3 -> 13 valid patch-start positions per axis
    # (0..12). Foreground cube spans indices [5,11) per axis (6 voxels): a
    # patch [z0,z0+4) overlaps it iff z0 in {2,...,10} (9/13 positions per
    # axis), giving a per-draw hit probability of (9/13)^3 ~= 0.332. The
    # retry loop allows up to 6 draws (1 initial + 5 retries) before giving
    # up, so P(at least one hit in 6 draws) ~= 1-(1-0.332)^6 ~= 0.91 --
    # comfortably distinguishable from the single-draw ~0.33 baseline if the
    # retry loop is doing its job.
    image = np.random.rand(16, 16, 16).astype(np.float32)
    labels = np.zeros((16, 16, 16), dtype=np.int16)
    labels[5:11, 5:11, 5:11] = 1

    data_dir = _make_data_dir(tmp_path, image, labels)
    volume_dims = (4, 4, 4)
    ds = VesselPatchDataset(
        data_dir, batch_size=1, volume_dims=volume_dims, n_classes=2, vessel_threshold=0.001
    )

    random.seed(7)
    np.random.seed(7)
    foreground_hits = 0
    trials = 50
    for _ in range(trials):
        X, y = ds._data_generation(["ds0"])
        frac = y[0].astype(bool).mean()
        if frac > 0:
            foreground_hits += 1

    single_draw_baseline = (9 / 13) ** 3  # ~= 0.332
    assert foreground_hits / trials > single_draw_baseline + 0.2, (
        f"expected the foreground-biased retry to push the hit rate well above the "
        f"single-draw baseline ({single_draw_baseline:.2f}), got {foreground_hits}/{trials}"
    )
