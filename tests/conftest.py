import random

import numpy as np
import pytest

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OCTA_IMAGE_PATH = DATA_DIR / "OCTA-Data.tif"
OCTA_LABEL_PATH = DATA_DIR / "OCTA-Labels.tif"


@pytest.fixture(scope="session")
def octa_image_path():
    if not OCTA_IMAGE_PATH.exists():
        pytest.skip(f"OCTA fixture image not found at {OCTA_IMAGE_PATH}")
    return str(OCTA_IMAGE_PATH)


@pytest.fixture(scope="session")
def octa_label_path():
    if not OCTA_LABEL_PATH.exists():
        pytest.skip(f"OCTA fixture labels not found at {OCTA_LABEL_PATH}")
    return str(OCTA_LABEL_PATH)


@pytest.fixture(scope="session")
def octa_volume():
    """Full OCTA fixture volume as a numpy array, shape (Z,X,Y)."""
    from skimage import io

    if not OCTA_IMAGE_PATH.exists():
        pytest.skip(f"OCTA fixture image not found at {OCTA_IMAGE_PATH}")
    return io.imread(str(OCTA_IMAGE_PATH))


@pytest.fixture(scope="session")
def octa_labels():
    """Full OCTA fixture labels as a numpy array, shape (Z,X,Y)."""
    from skimage import io

    if not OCTA_LABEL_PATH.exists():
        pytest.skip(f"OCTA fixture labels not found at {OCTA_LABEL_PATH}")
    return io.imread(str(OCTA_LABEL_PATH))


@pytest.fixture
def octa_patch(octa_volume, octa_labels):
    """A small (32,32,32) sub-volume crop of the OCTA fixture, fast for unit tests."""
    z0, x0, y0 = 0, 0, 0
    dz, dx, dy = 32, 32, 32
    img = np.asarray(octa_volume[z0 : z0 + dz, x0 : x0 + dx, y0 : y0 + dy])
    lbl = np.asarray(octa_labels[z0 : z0 + dz, x0 : x0 + dx, y0 : y0 + dy])
    return img, lbl


@pytest.fixture(autouse=True)
def fixed_seed():
    """Seed all RNGs used across the codebase (random, numpy, and torch/tf if importable)
    for reproducible test behaviour, and force CPU execution for parity-sensitive tests."""
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    seed = 1234
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass

    yield
