"""Unit tests for the pure numpy/dask/skimage helper functions in tUbeNet_functions.py.

These functions have no TensorFlow/PyTorch dependency and are untouched by the
TF -> PyTorch migration, but had zero test coverage before this migration began.
"""
import dask.array as da
import numpy as np
import pytest

import tUbeNet_functions as tube


# ---------------------------------------------------------------------------
# auto_pad
# ---------------------------------------------------------------------------
def test_auto_pad_exact_multiple_of_stride():
    # shape=10, dim=4, stride=2 -> already exactly coverable, pad = 2 each side (half=dim//2)
    img = da.from_array(np.zeros((10, 10, 10), dtype=np.float32), chunks=10)
    padded, pad_widths = tube.auto_pad(img, volume_dims=(4, 4, 4), stride=np.array([2, 2, 2]))

    assert pad_widths == [(2, 2), (2, 2), (2, 2)]
    assert padded.shape == (14, 14, 14)


def test_auto_pad_requires_extra_coverage_padding():
    # shape=9, dim=4, stride=2: target_size = ceil((9-4)/2)*2+4 = 3*2+4=10, total_pad=1
    # half=2, before=max(2, 1//2)=max(2,0)=2, after=max(1-2,2)=max(-1,2)=2 -> new_shape=13
    img = da.from_array(np.zeros((9, 9, 9), dtype=np.float32), chunks=9)
    padded, pad_widths = tube.auto_pad(img, volume_dims=(4, 4, 4), stride=np.array([2, 2, 2]))

    assert pad_widths == [(2, 2), (2, 2), (2, 2)]
    assert padded.shape == (13, 13, 13)


def test_auto_pad_reflect_mode_preserves_values_in_interior():
    data = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    img = da.from_array(data, chunks=4)
    padded, pad_widths = tube.auto_pad(img, volume_dims=(4, 4, 4), stride=np.array([2, 2, 2]))
    padded = np.asarray(padded)

    bz, bx, by = pad_widths[0][0], pad_widths[1][0], pad_widths[2][0]
    np.testing.assert_array_equal(padded[bz : bz + 4, bx : bx + 4, by : by + 4], data)


# ---------------------------------------------------------------------------
# list_image_files
# ---------------------------------------------------------------------------
def test_list_image_files_directory(tmp_path):
    (tmp_path / "b.tif").write_bytes(b"")
    (tmp_path / "a.tif").write_bytes(b"")
    (tmp_path / "subdir").mkdir()

    directory, filenames = tube.list_image_files(str(tmp_path))

    assert directory == str(tmp_path)
    assert filenames == ["a.tif", "b.tif"]  # sorted alphabetically, subdir excluded


def test_list_image_files_single_file(tmp_path):
    f = tmp_path / "single.tif"
    f.write_bytes(b"")

    directory, filenames = tube.list_image_files(str(f))

    assert directory == str(tmp_path)
    assert filenames == ["single.tif"]


def test_list_image_files_missing_path_returns_none():
    directory, filenames = tube.list_image_files("/path/does/not/exist/at/all")
    assert directory is None
    assert filenames is None


# ---------------------------------------------------------------------------
# crop_from_labels
# ---------------------------------------------------------------------------
def test_crop_from_labels_crops_to_nonzero_bounding_box():
    labels_np = np.zeros((10, 10, 10), dtype=np.int16)
    labels_np[2:4, 3:6, 1:2] = 1  # nonzero region z:[2,3], x:[3,4,5], y:[1]
    data_np = np.random.rand(10, 10, 10).astype(np.float32)

    labels = da.from_array(labels_np, chunks=10)
    data = da.from_array(data_np, chunks=10)

    cropped_labels, cropped_data = tube.crop_from_labels(labels, data)
    cropped_labels = np.asarray(cropped_labels)
    cropped_data = np.asarray(cropped_data)

    assert cropped_labels.shape == (2, 3, 1)
    np.testing.assert_array_equal(cropped_labels, labels_np[2:4, 3:6, 1:2])
    np.testing.assert_array_equal(cropped_data, data_np[2:4, 3:6, 1:2])


# ---------------------------------------------------------------------------
# split_train_test
# ---------------------------------------------------------------------------
def test_split_train_test_splits_along_z_axis():
    data_np = np.arange(10 * 4 * 4, dtype=np.float32).reshape(10, 4, 4)
    labels_np = np.arange(10 * 4 * 4, dtype=np.int16).reshape(10, 4, 4)
    data = da.from_array(data_np, chunks=10)
    labels = da.from_array(labels_np, chunks=10)

    train_data, train_labels, test_data, test_labels = tube.split_train_test(
        labels, data, val_fraction=0.2
    )

    # n_training_imgs = 10 - floor(10*0.2) = 10 - 2 = 8
    assert train_data.shape[0] == 8
    assert test_data.shape[0] == 2
    np.testing.assert_array_equal(np.asarray(train_data), data_np[:8])
    np.testing.assert_array_equal(np.asarray(test_data), data_np[8:])
    np.testing.assert_array_equal(np.asarray(train_labels), labels_np[:8])
    np.testing.assert_array_equal(np.asarray(test_labels), labels_np[8:])


# ---------------------------------------------------------------------------
# fix_label_format
# ---------------------------------------------------------------------------
def test_fix_label_format_merges_channels_with_sequential_relabelling():
    # Z=1, X=2, Y=2, C=2
    seg = np.zeros((1, 2, 2, 2), dtype=np.int16)
    seg[0, 0, 0, 0] = 1  # channel 0, value 1 -> should become class 1
    seg[0, 0, 1, 1] = 1  # channel 1, value 1 -> should become class 2
    seg[0, 1, 0, 1] = 2  # channel 1, value 2 -> should become class 3

    merged = np.asarray(tube.fix_label_format(seg, chunks=(1, 2, 2)))

    assert merged.shape == (1, 2, 2)
    assert merged[0, 0, 0] == 1
    assert merged[0, 0, 1] == 2
    assert merged[0, 1, 0] == 3
    assert merged[0, 1, 1] == 0


def test_fix_label_format_rejects_wrong_ndim():
    seg = np.zeros((2, 2, 2), dtype=np.int16)  # missing channel axis
    with pytest.raises(AssertionError):
        tube.fix_label_format(seg, chunks=(2, 2, 2))


# ---------------------------------------------------------------------------
# data_preprocessing (exercised against the real repo-checked-in OCTA fixture)
# ---------------------------------------------------------------------------
def test_data_preprocessing_normalises_image_and_labels(octa_image_path, octa_label_path):
    img, seg = tube.data_preprocessing(
        image_path=octa_image_path, label_path=octa_label_path, chunks=(32, 32, 32)
    )

    img_np = np.asarray(img)
    assert img_np.dtype == np.float32
    assert img_np.min() >= 0.0
    assert img_np.max() <= 1.0
    assert img_np.max() > img_np.min()  # not a degenerate all-zero rescale

    seg_np = np.asarray(seg)
    classes = np.unique(seg_np)
    # classes must be consecutive integers starting at 0 after remapping
    np.testing.assert_array_equal(np.sort(classes), np.arange(len(classes)))


def test_data_preprocessing_without_labels_returns_none(octa_image_path):
    img, seg = tube.data_preprocessing(image_path=octa_image_path, label_path=None, chunks=(32, 32, 32))
    assert seg is None
    assert np.asarray(img).dtype == np.float32
