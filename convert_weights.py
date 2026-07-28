# -*- coding: utf-8 -*-
"""Converts trained weights from the archived Keras tUbeNet model
(legacy_tf/model.py) into the current PyTorch tUbeNet model (model.py).

Also usable as a CLI (see scripts/convert_tf_to_torch_weights.py) so users
with an existing .h5/.weights.h5 checkpoint (their own fine-tuned model, or
the pretrained weights referenced in the README) can migrate without
retraining.
"""
import numpy as np
import torch


def convert_conv3d_kernel(kernel):
    """Keras Conv3D kernel (kD,kH,kW,Cin,Cout) -> PyTorch Conv3d weight (Cout,Cin,kD,kH,kW)."""
    return np.transpose(kernel, (4, 3, 0, 1, 2))


def convert_conv3d_transpose_kernel(kernel):
    """Keras Conv3DTranspose kernel (kD,kH,kW,Cout,Cin) -> PyTorch ConvTranspose3d
    weight (Cin,Cout,kD,kH,kW). Note Keras's axis order for a *transposed* conv
    kernel already has Cout before Cin (the reverse of a regular Conv3D kernel),
    so this transpose ends up using the same permutation tuple as
    convert_conv3d_kernel, but is kept as a distinct, independently-tested
    function since a mistake here would silently produce a shape-valid but
    numerically wrong kernel."""
    return np.transpose(kernel, (4, 3, 0, 1, 2))


def convert_dense_kernel(kernel):
    """Keras Dense kernel (in_features, out_features) -> PyTorch Linear weight (out_features, in_features)."""
    return kernel.T


def _set_conv(torch_conv, tf_layer, transpose=False):
    kernel = np.asarray(tf_layer.kernel)
    bias = np.asarray(tf_layer.bias)
    w = convert_conv3d_transpose_kernel(kernel) if transpose else convert_conv3d_kernel(kernel)
    with torch.no_grad():
        torch_conv.weight.copy_(torch.as_tensor(w))
        torch_conv.bias.copy_(torch.as_tensor(bias))


def _set_groupnorm(torch_norm, tf_layer):
    gamma = np.asarray(tf_layer.gamma)
    beta = np.asarray(tf_layer.beta)
    with torch.no_grad():
        torch_norm.weight.copy_(torch.as_tensor(gamma))
        torch_norm.bias.copy_(torch.as_tensor(beta))


def _set_linear(torch_linear, tf_layer):
    kernel = np.asarray(tf_layer.kernel)
    bias = np.asarray(tf_layer.bias)
    with torch.no_grad():
        torch_linear.weight.copy_(torch.as_tensor(convert_dense_kernel(kernel)))
        torch_linear.bias.copy_(torch.as_tensor(bias))


def load_encode_block(torch_block, tf_layer):
    _set_conv(torch_block.conv1, tf_layer.conv1)
    _set_conv(torch_block.conv2, tf_layer.conv2)
    _set_groupnorm(torch_block.norm, tf_layer.norm)


def load_ublock(torch_block, tf_layer):
    _set_conv(torch_block.conv1, tf_layer.conv1)
    _set_conv(torch_block.conv2, tf_layer.conv2)
    _set_groupnorm(torch_block.norm, tf_layer.norm)


def load_attn_block(torch_block, tf_layer):
    _set_conv(torch_block.Wq, tf_layer.Wq)
    _set_conv(torch_block.Wk, tf_layer.Wk)
    _set_conv(torch_block.map, tf_layer.map)


def load_decode_block(torch_block, tf_layer):
    _set_conv(torch_block.transpose, tf_layer.transpose, transpose=True)
    _set_conv(torch_block.conv, tf_layer.conv)
    _set_groupnorm(torch_block.norm, tf_layer.norm)
    if torch_block.attention:
        load_attn_block(torch_block.attn, tf_layer.attn)


def load_encoder_only_output(torch_block, tf_layer):
    _set_linear(torch_block.dense1, tf_layer.dense1)
    _set_linear(torch_block.dense2, tf_layer.dense2)


def load_tf_weights_into_torch_model(torch_model, tf_model):
    """Transfers weights from a built Keras tUbeNet model (legacy_tf/model.py)
    into a matching PyTorch tUbeNet model (model.py), block by block, looked
    up by the explicit layer names assigned in legacy_tf/model.py's build_model
    (encode1..encode5, ubottleneck, decode1..decode5 or encoder_only_output,
    classifier) rather than positional indexing (`model.layers[i]`), which is
    what legacy_tf/model.py's own load_encoder() relies on.

    Both models must have been constructed with matching n_classes,
    input_dims, alpha, and attention settings.
    """
    load_encode_block(torch_model.encode1, tf_model.get_layer('encode1'))
    load_encode_block(torch_model.encode2, tf_model.get_layer('encode2'))
    load_encode_block(torch_model.encode3, tf_model.get_layer('encode3'))
    load_encode_block(torch_model.encode4, tf_model.get_layer('encode4'))
    load_encode_block(torch_model.encode5, tf_model.get_layer('encode5'))

    load_ublock(torch_model.ubottleneck, tf_model.get_layer('ubottleneck'))

    if torch_model.encoder_only:
        load_encoder_only_output(torch_model.encoder_only_output, tf_model.get_layer('encoder_only_output'))
    else:
        load_decode_block(torch_model.decode1, tf_model.get_layer('decode1'))
        load_decode_block(torch_model.decode2, tf_model.get_layer('decode2'))
        load_decode_block(torch_model.decode3, tf_model.get_layer('decode3'))
        load_decode_block(torch_model.decode4, tf_model.get_layer('decode4'))
        load_decode_block(torch_model.decode5, tf_model.get_layer('decode5'))
        _set_conv(torch_model.classifier, tf_model.get_layer('classifier'))

    return torch_model
