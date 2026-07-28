"""End-to-end numerical parity test for tUbeNet_functions.predict_segmentation_dask:
the strongest parity signal in the suite, since everything in that pipeline
(auto_pad, Hamming-window blending, sliding-window tiling, softmax
normalisation, argmax) is framework-agnostic numpy/dask/scipy math -- the
*only* framework-specific call site is `model.predict(patch, verbose=0)`.

Uses the repo-checked-in OCTA-Data.tif/OCTA-Labels.tif fixture, converted to
zarr via the real production preprocessing.py functions (data_preprocessing +
save_as_zarr_array), exercising them as a bonus regression check.

Weights are freshly Keras-initialised then transferred to the PyTorch model
via convert_weights.py (no trained checkpoint available -- this validates
architecture/pipeline parity, not learned segmentation quality).

Requires both TensorFlow and PyTorch installed (the TF side is the archived
implementation in legacy_tf/) -- an on-demand check, not part of the
routine (TF-free) test suite; see legacy_tf/README.md.
"""
import pickle

import numpy as np
import pytest
import dask.array as da

tf = pytest.importorskip("tensorflow")
torch = pytest.importorskip("torch")

import convert_weights as cw
from legacy_tf import model as tf_model
import model as torch_model
import tUbeNet_functions as tube

pytestmark = [pytest.mark.parity, pytest.mark.slow]

VOLUME_DIMS = (32, 32, 32)
OVERLAP = (8, 8, 8)
N_CLASSES = 2


@pytest.fixture(scope="module")
def octa_zarr_path(tmp_path_factory, octa_image_path, octa_label_path):
    """Converts the OCTA fixture tif files to a zarr store via the real
    data_preprocessing()/save_as_zarr_array() functions, returning the
    image zarr array's path (predict_segmentation_dask only reads the
    image) -- read back from the pickled DataHeader exactly as
    predict.py/test.py do, since save_as_zarr_array's own return value is
    the parent output_path, not the array path itself."""
    out_dir = tmp_path_factory.mktemp("octa_zarr")
    img, seg = tube.data_preprocessing(image_path=octa_image_path, label_path=octa_label_path, chunks=(32, 32, 32))
    _save_path, header_name = tube.save_as_zarr_array(
        img, labels=seg, output_path=str(out_dir), output_name="octa", chunks=(32, 32, 32)
    )
    with open(header_name, "rb") as f:
        header = pickle.load(f)
    return header.image_filename


def test_predict_segmentation_dask_matches_between_tf_and_torch(tmp_path, octa_zarr_path):
    tf.random.set_seed(0)
    tf_wrapper = tf_model.tUbeNet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, dropout=0.0)
    built_tf_model = tf_wrapper.build_model(encoder_only=False)

    torch_wrapper = torch_model.tUbeNet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, dropout=0.0, encoder_only=False)
    cw.load_tf_weights_into_torch_model(torch_wrapper, built_tf_model)
    torch_wrapper.eval()

    tf_out_store = str(tmp_path / "tf_pred.zarr")
    torch_out_store = str(tmp_path / "torch_pred.zarr")

    tube.predict_segmentation_dask(
        built_tf_model, octa_zarr_path, tf_out_store,
        volume_dims=VOLUME_DIMS, overlap=OVERLAP, n_classes=N_CLASSES,
    )
    tube.predict_segmentation_dask(
        torch_wrapper, octa_zarr_path, torch_out_store,
        volume_dims=VOLUME_DIMS, overlap=OVERLAP, n_classes=N_CLASSES,
    )

    tf_softmax = np.asarray(da.from_zarr(tf_out_store, component="softmax"))
    torch_softmax = np.asarray(da.from_zarr(torch_out_store, component="softmax"))
    tf_labels = np.asarray(da.from_zarr(tf_out_store, component="labels"))
    torch_labels = np.asarray(da.from_zarr(torch_out_store, component="labels"))

    assert tf_softmax.shape == torch_softmax.shape
    # Blending overlapping patches accumulates float error beyond the
    # per-block/full-model tolerances used in test_model_blocks_parity.py.
    np.testing.assert_allclose(torch_softmax, tf_softmax, rtol=1e-3, atol=1e-3)

    # argmax near a ~0.5 decision boundary can flip from tiny softmax
    # differences even when the underlying probabilities agree closely --
    # allow a small mismatch fraction rather than requiring exact equality.
    mismatch_fraction = np.mean(tf_labels != torch_labels)
    assert mismatch_fraction < 0.001, f"label mismatch fraction {mismatch_fraction:.5f} exceeds tolerance"
