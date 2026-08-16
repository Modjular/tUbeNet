[![DOI](https://zenodo.org/badge/187050295.svg)](https://doi.org/10.5281/zenodo.15683547) [![DOI](https://img.shields.io/badge/DOI-10.1093%2Fbiomethods%2Fbpaf087-blue)](https://doi.org/10.1093/biomethods/bpaf087) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
# tUbeNet
tUbeNet is a 3D convolutional neural network (CNN) for semantic segmentation of vasculature from 3D grayscale medical images. It was trained on varied data across different modalities, scales and pathologies, to create a generalisable foundation model, which can be fine-tuned to new images with a minimal additional training ([Paper here](https://doi.org/10.1093/biomethods/bpaf087)).

* Download pretrained weights [here](https://doi.org/10.5522/04/25498603.v2).
* The original training/test data can be found [here](https://doi.org/10.5522/04/25715604.v1).
* Contact: natalie.holroyd.16@ucl.ac.uk for questions, troubleshooting and tips!

![github_fig](https://github.com/natalie11/tUbeNet/assets/30265332/49dde486-2e54-41e1-98cc-f83f6f910688)

## Installation
tUbetnet uses Python 3.11 and Tensorflow 2.20. You can create an environment for running tUbenet using **pip** or **conda**.

### Option 1: Conda
First install anaconda or miniconda following the instructions [here](https://www.anaconda.com/docs/getting-started/anaconda/install).
You can then create a new virtual environment using the .yml file included in this repository by running this command in your command prompt.
```
# Create environment from YAML
conda env create -f tubenet_env.yml
# Activate environment
conda activate tubenet
```

### Option 2: Pip
Create a virtual environment using venv and then install all the required libraries using pip.
```
# Create Environment
python -m venv '\path\to\environment'
# Activate Environment
'\path\to\environment\Scripts\activate.bat'
# Install requirements
pip install -r requirements.txt
```

**Note on GPU usage:** tUbenet has been tested with CUDA 12.9 and cudnn 9.3 (pinned in requirements.txt and tubenet_env.yml). These versions are compatible with Nvidia GPUs with the Pascal microachritecture (e.g. GeForce GTX 10 series) and newer. GPU users will need a Nvidia driver >=525.60.13. On memory usage: the pre-trained model was trained on two 8 GB Nvidia GeForce GTX 1080 GPUs, but tUbeNet is also compatible with single GPU training. Peak memory usage was measured at 5.49 GB when training on a single GPU. Inference time was 222 ms per 64x64x64 volume when run on a single GPU.

**Note for Windows/ MacOS users:** TensorFlow no longer supports GPU usage on Windows or Mac. You can still run tUbnet with CPU only - just make sure you DELETE the Nvidia packages from requirements.txt / tubenet_env.yml before installing. Or see [tensorflow's website](https://www.tensorflow.org/install/pip#windows-wsl2) for instructions on using Windows Subsystem for Linux (WSL) to allow GPU utilization on a Windows machine. 

## How to use

**Note:** this repository is being migrated to an inference-only tool. Training, fine-tuning and the Zarr-based data pipeline have been removed; `run_predict.py` is a single self-contained script that loads a trained model and segments a tiff volume. Small volumes of OCT-A imaging data (OCTA-Data.tif) and paired manual labels (OCTA-Labels.tif) are provided for quick testing.

### Predicting on unlabelled data

`run_predict.py` loads a tiff volume into memory, runs the model over overlapping patches (blended with a Hann window to avoid seams), and writes the predicted labels back out as a tiff.

```
python run_predict.py \
    --image_path 'data/OCTA-Data.tif' \
    --model_weights 'path/to/pretrained_model.weights.h5' \
    --output_path 'path/to/segmentation.tif' \
    --volume_dims 64 64 64 \
    --overlap 32 32 32
```

Key arguments:

```--image_path``` → Path to the input tiff volume.

```--model_weights``` → Path to trained model weights.

```--output_path``` → Path to write the predicted labels (tiff).

```--volume_dims``` → The size of image patches passed to the model (default: 64 64 64). Note: this should match the patch size used during training.

```--overlap``` → Patches overlap and are blended together to avoid boundary artefacts. Defaults to half of volume_dims; can be reduced to speed up inference or increased for smoother blending.

```--n_classes``` → Number of classes the model predicts (default: 2).

```--attention``` → Set this flag if the model was built with attention blocks in place of skip connections.

This is a first pass aimed at readability, not scale: the whole volume is held in memory. Whole-repo whittling down to inference-only, and chunked/out-of-core processing for very large volumes, can be layered on top as the migration continues.

## Citing
If you use this model in any published work, please cite our [paper](https://doi.org/10.1093/biomethods/bpaf087).
