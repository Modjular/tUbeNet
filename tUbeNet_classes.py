# -*- coding: utf-8 -*-
"""tUbeNet 3D
U-Net based CNN for vessel segmentation

Developed by Natalie Holroyd (UCL)

DataHeader and DataDir are plain pickle-able containers with no deep
learning framework dependency, unchanged since the TensorFlow/Keras
implementation. VesselPatchDataset and the TensorBoard logging helpers are
the PyTorch implementation, replacing the archived Keras `DataGenerator`
(a `tf.keras.utils.Sequence`) and `MetricDisplayCallback`/
`ImageDisplayCallback`/`FilterDisplayCallback` (`tf.keras.callbacks.Callback`
subclasses) -- see legacy_tf/ and the `tf-keras-final` git tag for those.
"""

#Import libraries
import math
import random
import pickle
import os
join = os.path.join

import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import dask.array as da
from scipy.ndimage import rotate, zoom
#---------------------------------------------------------------------------------------------------------------------------------------------
class DataHeader:
    def __init__(self, ID=None, image_dims=(1024,1024,1024), image_filename=None, label_filename=None):
	    'Initialization'
	    self.ID = ID
	    self.image_dims = image_dims
	    self.image_filename = image_filename
	    self.label_filename = label_filename
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

class DataDir:
	def __init__(self, list_IDs, image_dims=(1024,1024,1024), image_filenames=None, label_filenames=None, data_type='float64', exclude_region=None):
	    'Initialization'
	    self.image_dims = image_dims
	    self.image_filenames = image_filenames
	    self.label_filenames = label_filenames
	    self.list_IDs = list_IDs
	    self.data_type = data_type
	    self.exclude_region = exclude_region


class VesselPatchDataset(Dataset):
    """PyTorch port of the archived Keras `DataGenerator`.

    One __getitem__ call returns a full batch (not a single sample) -- use
    with `DataLoader(dataset, batch_size=None, shuffle=False, num_workers=N)`
    so DataLoader does no additional collation, matching the original
    Keras Sequence's "one index -> one batch" contract exactly.

    Output layout is channels-first (unlike the original's channels-last):
    X has shape (N, 1, Z, X, Y), y is one-hot with shape (N, n_classes, Z, X, Y).

    `shuffle` is accepted for CLI/API compatibility with the original but,
    like the original (whose on_epoch_end() shuffles self.indexes, an
    attribute never read anywhere else), has no effect on sampling: batches
    are always drawn via weighted random choice over dataset IDs, not via
    any shuffled index sequence.
    """

    def __init__(self, data_dir, batch_size=32, volume_dims=(64, 64, 64), shuffle=True,
                 n_classes=2, dataset_weighting=None, augment=False, vessel_threshold=0.001):
        self.volume_dims = volume_dims
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.data_dir = data_dir
        self.n_classes = n_classes
        self.dataset_weighting = dataset_weighting
        self.augment = augment
        self.vessel_threshold = vessel_threshold

        self._images = [da.from_zarr(p) for p in self.data_dir.image_filenames]
        self._labels = [da.from_zarr(p) for p in self.data_dir.label_filenames]

    def __len__(self):
        """Denotes the max number of batches per epoch"""
        batches = 0
        for i in range(len(self.data_dir.list_IDs)):
            batches_per_dataset = int(
                np.floor(np.prod(self.data_dir.image_dims[i]) / np.prod(self.volume_dims))
            )
            batches += batches_per_dataset
        return batches

    def __getitem__(self, index):
        """Generate one batch of data"""
        if len(self.data_dir.list_IDs) > 2:
            list_IDs_temp = random.choices(self.data_dir.list_IDs, weights=self.dataset_weighting, k=self.batch_size)
        else:
            list_IDs_temp = [self.data_dir.list_IDs[0]] * self.batch_size

        X, y = self._data_generation(list_IDs_temp)
        if self.augment:
            X, y = self._augmentation(X, y)

        X_t = torch.as_tensor(X, dtype=torch.float32).unsqueeze(1)  # (N,Z,X,Y) -> (N,1,Z,X,Y)
        y_t = F.one_hot(torch.as_tensor(y, dtype=torch.int64), num_classes=self.n_classes)  # (N,Z,X,Y,C)
        y_t = y_t.permute(0, 4, 1, 2, 3).to(torch.float32)  # -> (N,C,Z,X,Y)
        return X_t, y_t

    def random_coordinates(self, image_dims, exclude_region):
        coords = np.zeros(3)
        for ax in range(3):
            coords[ax] = random.randint(0, (image_dims[ax] - self.volume_dims[ax]))
            if exclude_region[ax] is not None:
                exclude = range(exclude_region[ax][0] - self.volume_dims[ax], exclude_region[ax][1])
                while coords[ax] in exclude:  # if coordinate falls in excluded region, generate new coordinate
                    coords[ax] = random.randint(0, (image_dims[ax] - self.volume_dims[ax]))
        return coords

    def _data_generation(self, list_IDs_temp):
        """Generates data containing batch_size samples"""  # X : (n_samples, *dim)
        X = np.empty((self.batch_size, *self.volume_dims))
        y = np.empty((self.batch_size, *self.volume_dims))
        for i, ID_temp in enumerate(list_IDs_temp):
            index = self.data_dir.list_IDs.index(ID_temp)

            X_da = self._images[index]
            y_da = self._labels[index]

            vessels_present = False
            count = 0
            while not vessels_present:
                count += 1
                z0, x0, y0 = self.random_coordinates(
                    self.data_dir.image_dims[index], self.data_dir.exclude_region[index]
                )
                dz, dx, dy = self.volume_dims
                y_slice = y_da[z0 : z0 + dz, x0 : x0 + dx, y0 : y0 + dy]
                y_slice = y_slice.compute()  # brings just this sub-volume to RAM as np.array

                frac = y_slice.astype(bool).mean()
                if frac > self.vessel_threshold or count > 5:
                    vessels_present = True
                if vessels_present:
                    X_slice = X_da[z0 : z0 + dz, x0 : x0 + dx, y0 : y0 + dy]
                    X_slice = X_slice.compute()

            X[i] = X_slice.astype(np.float32)
            y[i] = y_slice.astype(np.int32)
        return X, y

    def _augmentation(self, X, y):
        # Apply data augmentations to each image/label pair in batch
        for i in range(self.batch_size):
            # Rotate
            angle = np.random.uniform(-30, 30, size=1)
            X[i] = rotate(X[i], angle.item(), reshape=False, order=3, mode='reflect')
            y[i] = rotate(y[i], angle.item(), reshape=False, order=0, mode='reflect')
            # Zoom and crop
            scale = np.random.uniform(1.0, 1.25, size=1)
            Xzoom = zoom(X[i], scale.item(), order=3, mode='reflect')
            yzoom = zoom(y[i], scale.item(), order=0, mode='reflect')
            (d, h, w) = X[i].shape
            (dz, hz, wz) = Xzoom.shape
            dz = int((dz - d) // 2)
            hz = int((hz - h) // 2)
            wz = int((wz - w) // 2)
            X[i] = Xzoom[dz : int(dz + d), hz : int(hz + h), wz : int(wz + w)]
            y[i] = yzoom[dz : int(dz + d), hz : int(hz + h), wz : int(wz + w)]
            # Flip
            # NB: do not flip in z axis due to asymmetric PSF in HREM data
            axes = np.random.randint(4, size=1)
            if axes == 0:
                X[i] = np.flip(X[i], 1)
                y[i] = np.flip(y[i], 1)
            elif axes == 1:
                X[i] = np.flip(X[i], 2)
                y[i] = np.flip(y[i], 2)
            elif axes == 2:
                X[i] = np.flip(X[i], (1, 2))
                y[i] = np.flip(y[i], (1, 2))
            # if axes==3, no flip
        return X, y


# ---------------------------------------------------------------------------
# TensorBoard logging (ported from the three tf.keras.callbacks.Callback
# subclasses previously in this file, see legacy_tf/ / the tf-keras-final
# git tag). These are plain functions, called explicitly at the end of each
# epoch from the manual PyTorch training loop (see train.py), rather than
# Keras Callback objects invoked by model.fit.
# ---------------------------------------------------------------------------
def log_scalars(writer, logs, epoch):
    """Logs every metric in `logs` (a dict of name -> float) as a TensorBoard scalar."""
    for name, value in logs.items():
        writer.add_scalar(name, value, epoch)


@torch.no_grad()
def log_image_preview(writer, model, dataset, epoch, index=0):
    """Runs `model` on a fixed batch from `dataset` (by index), and logs the
    input/label/prediction center z-slice of the first item in that batch as
    TensorBoard images."""
    was_training = model.training
    model.eval()

    x, y = dataset[index]  # x: (N,1,Z,X,Y), y: (N,C,Z,X,Y) one-hot
    pred = model(x)  # (N,C,Z,X,Y)

    z_centre = x.shape[2] // 2
    img = x[0, :, z_centre, :, :]  # (1,X,Y)
    labels = torch.argmax(y[0, :, z_centre, :, :], dim=0, keepdim=True).to(torch.float32)  # (1,X,Y)
    pred_labels = torch.argmax(pred[0, :, z_centre, :, :], dim=0, keepdim=True).to(torch.float32)  # (1,X,Y)

    writer.add_image("Example output/input", img, epoch)
    writer.add_image("Example output/label", labels, epoch)
    writer.add_image("Example output/prediction", pred_labels, epoch)

    if was_training:
        model.train()


def _find_grid_dims(n):
    for i in range(int(math.sqrt(float(n))), 0, -1):
        if n % i == 0:
            return (i, int(n / i))


@torch.no_grad()
def log_filter_grid(writer, model, epoch, layer_name="encode1", conv_name="conv1"):
    """Visualises the central z-slice of every filter in a chosen conv layer
    (default: the first conv of encode1, mirroring the original's "first
    block after the input layer") as a grid image."""
    import matplotlib.pyplot as plt

    layer = getattr(model, layer_name)
    conv = getattr(layer, conv_name)
    filters = conv.weight.detach().cpu().numpy()  # (Cout, Cin, kD, kH, kW)
    n = filters.shape[0]

    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min + 1e-12)
    cz = int(math.ceil(filters.shape[2] / 2))

    rows, cols = _find_grid_dims(n)
    fig = plt.figure()
    for idx in range(n):
        ax = fig.add_subplot(rows, cols, idx + 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.imshow(filters[idx, 0, cz - 1, :, :])
    writer.add_figure(f"{layer_name}.{conv_name} filters", fig, epoch)
    plt.close(fig)
