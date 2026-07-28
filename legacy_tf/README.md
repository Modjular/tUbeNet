# legacy_tf

Archived TensorFlow/Keras implementation of tUbeNet, superseded by the
PyTorch implementation now at the repo root (`model.py`, `tUbeNet_metrics.py`,
etc). Kept, rather than deleted outright, because it's still needed by:

- `scripts/convert_tf_to_torch_weights.py` — migrates an existing
  `.h5`/`.weights.h5` checkpoint trained with this TF implementation (e.g.
  the pretrained weights referenced in the top-level README) to the PyTorch
  model's `.pt` state_dict format.
- The on-demand parity tests (`tests/unit/test_model_blocks_parity.py`'s
  full-model cases, `tests/integration/test_predict_segmentation_dask_parity.py`)
  that verify the PyTorch port against a live TF model. These require both
  TensorFlow and PyTorch installed and are not part of the routine (`pytest
  -m "not parity"`) test suite — the smaller-scale parity checks (loss/metric
  functions, individual model blocks) instead compare against cached
  reference arrays in `tests/reference_data/`, which don't need TensorFlow.

The full pre-migration codebase (including the Keras `DataGenerator` and
TensorBoard callback classes, which aren't reproduced here since nothing
still imports them) remains available via the `tf-keras-final` git tag.

Do not add new features here — this package is frozen.
