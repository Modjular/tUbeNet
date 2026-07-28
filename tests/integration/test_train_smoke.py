"""Training-loop smoke test for the PyTorch training loop in train.py.

Per the migration plan, optimizer/backprop numerics genuinely diverge across
frameworks even from identical init, so this is deliberately NOT a
TF-vs-PyTorch parity test (unlike the rest of the parity-marked suite) --
just "does it train": loss should move and must not NaN/diverge over a
handful of steps on the real (tiny) OCTA fixture data.
"""
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tUbeNet_functions as tube
from tUbeNet_classes import DataDir
from tUbeNet_classes_torch import VesselPatchDataset
from model_torch import tUbeNet
from train import run_epoch

pytestmark = pytest.mark.slow

VOLUME_DIMS = (32, 32, 32)
N_CLASSES = 2


@pytest.fixture(scope="module")
def octa_data_dir(tmp_path_factory, octa_image_path, octa_label_path):
    out_dir = tmp_path_factory.mktemp("octa_train_smoke")
    img, seg = tube.data_preprocessing(image_path=octa_image_path, label_path=octa_label_path, chunks=(32, 32, 32))
    _save_path, header_name = tube.save_as_zarr_array(
        img, labels=seg, output_path=str(out_dir), output_name="octa", chunks=(32, 32, 32)
    )
    with open(header_name, "rb") as f:
        header = pickle.load(f)
    return DataDir(
        list_IDs=[header.ID], image_dims=[header.image_dims], image_filenames=[header.image_filename],
        label_filenames=[header.label_filename], data_type=["float32"], exclude_region=[(None, None, None)],
    )


def test_training_loss_does_not_nan_and_moves(octa_data_dir):
    torch.manual_seed(0)
    device = torch.device("cpu")

    model = tUbeNet(n_classes=N_CLASSES, input_dims=VOLUME_DIMS, dropout=0.3).to(device)
    generator = VesselPatchDataset(
        octa_data_dir, batch_size=2, volume_dims=VOLUME_DIMS, n_classes=N_CLASSES,
        dataset_weighting=None, augment=False,
    )
    loss_fn = model.select_loss("DICE BCE", class_weights=None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    for _ in range(5):
        logs = run_epoch(model, generator, loss_fn, optimizer, steps=2, device=device, n_classes=N_CLASSES, train=True)
        assert np.isfinite(logs["loss"]), f"loss diverged to non-finite value: {logs['loss']}"
        losses.append(logs["loss"])

    assert all(np.isfinite(losses))
    # Not asserting strict monotonic decrease (5 tiny steps on random data is
    # noisy), just that training is actually happening: loss shouldn't be
    # frozen at its exact initial value across every step.
    assert len(set(np.round(losses, 6))) > 1, f"loss did not change across training steps: {losses}"
