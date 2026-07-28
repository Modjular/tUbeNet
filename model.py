# -*- coding: utf-8 -*-
"""tUbeNet 3D
U-Net based CNN for vessel segmentation

PyTorch implementation (originally developed as TensorFlow/Keras by Natalie
Holroyd, UCL; migrated to PyTorch -- see legacy_tf/ for the archived TF
implementation and CHANGELOG/git history for the migration).

Tensor layout: channels-first NCDHW throughout (PyTorch's native conv layout);
the archived TensorFlow/Keras implementation used channels-last NDHWC. Volume
axis order (Z, X, Y) is otherwise unchanged, i.e. an input tensor has shape
(N, 1, Z, X, Y).

Layer names (`self.encode1`, `self.decode1`, `self.classifier`, ...) match
the explicit `name=` kwargs assigned to the corresponding Keras layers in
legacy_tf/model.py's `build_model`, so convert_weights.py can pair them up
by name rather than by construction-order position when migrating an old
TF checkpoint.
"""
import math
import os
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

import tUbeNet_metrics as metrics


def he_uniform_(tensor, fan_in):
    """Matches Keras's 'he_uniform' kernel_initializer: uniform(-limit, limit)
    with limit = sqrt(6 / fan_in). PyTorch's default conv/linear init differs
    from this, so it must be applied explicitly for training-time behaviour
    to match the original (weight-transfer parity tests overwrite these
    values anyway, but a from-scratch torch training run needs this init to
    replicate the original architecture's training dynamics)."""
    limit = math.sqrt(6.0 / fan_in)
    with torch.no_grad():
        tensor.uniform_(-limit, limit)


def _init_conv_he_uniform(module):
    """Applies he_uniform to a Conv3d/ConvTranspose3d's weight and zeros its
    bias, matching Keras Conv3D/Conv3DTranspose defaults
    (kernel_initializer='he_uniform', bias_initializer='zeros')."""
    if isinstance(module, nn.ConvTranspose3d):
        # Keras Conv3DTranspose kernel fan_in is computed from the kernel's
        # (Cout, kD, kH, kW) — i.e. everything except the input-channel axis,
        # matching Keras's VarianceScaling(mode='fan_in') for transposed convs.
        fan_in = module.out_channels * module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
    else:
        fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
    he_uniform_(module.weight, fan_in)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def _init_linear_he_uniform(module):
    fan_in = module.in_features
    he_uniform_(module.weight, fan_in)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


GROUP_NORM_EPS = 1e-3  # matches tf.keras.layers.GroupNormalization default epsilon


"""Model blocks"""


class AttnBlock(nn.Module):
    """Ports AttnBlock.call from model.py exactly, including its unusual
    semantics: `tf.matmul(Wq(query), Wk(key), transpose_b=True)` on
    channels-last 5D tensors (N,Z,X,Y,C) batches over (N,Z,X) and contracts
    over the channel axis C, producing a (Y,Y) affinity matrix per batch
    element -- NOT a standard softmax self-attention. The `map` 1x1x1 conv
    is then applied treating that (Y,Y) matrix as (spatial=Y, channels=Y),
    so its in_channels is fixed to the Y-axis size of the volume (`y_dim`)
    -- this dependency on a fixed spatial size is inherent to the original
    design (Keras infers it implicitly at build time), not introduced here.
    """

    def __init__(self, channels, query_channels, key_channels, y_dim):
        super().__init__()
        self.channels = channels
        self.y_dim = y_dim
        # Wq/Wk both output `channels`, but their inputs (query vs key) can have
        # different channel counts -- e.g. in DecodeBlock, query=skip and
        # key=x=the previous decode stage's output, which generally differ.
        self.Wq = nn.Conv3d(query_channels, channels, kernel_size=3, padding=1)
        self.Wk = nn.Conv3d(key_channels, channels, kernel_size=3, padding=1)
        self.map = nn.Conv3d(y_dim, channels, kernel_size=1)
        _init_conv_he_uniform(self.Wq)
        _init_conv_he_uniform(self.Wk)
        _init_conv_he_uniform(self.map)

    def forward(self, query, key):
        # query, key: (N, C, Z, X, Y)
        w_query = self.Wq(query)
        w_key = self.Wk(key)

        # Replicate tf.matmul(w_query, w_key, transpose_b=True) on
        # channels-last (N,Z,X,Y,C) tensors exactly: permute to that layout,
        # batched-matmul over the last two dims, batching over (N,Z,X).
        wq_last = w_query.permute(0, 2, 3, 4, 1)  # (N,Z,X,Y,C)
        wk_last = w_key.permute(0, 2, 3, 4, 1)  # (N,Z,X,Y,C)
        dot_prod = torch.matmul(wq_last, wk_last.transpose(-2, -1))  # (N,Z,X,Y,Y)

        # Feed into `map` (a 1x1x1 conv treating the trailing Y as channels),
        # so move it back to channels-first: (N, C=Y, Z, X, Y).
        dot_prod = dot_prod.permute(0, 4, 1, 2, 3)
        attn_map = torch.sigmoid(self.map(dot_prod))  # (N, channels, Z, X, Y)
        return attn_map * query


class EncodeBlock(nn.Module):
    """Note: `self.norm` is a single GroupNorm module applied twice per
    forward pass (after conv1 and after conv2), sharing its learnable
    gamma/beta between both applications -- this mirrors model.py's
    EncodeBlock, where `self.norm` is one Keras layer instance called twice
    in `call()`, not two independently-parameterised norm layers."""

    def __init__(self, in_channels, channels=32, alpha=0.2, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(int(channels / 4), channels, eps=GROUP_NORM_EPS)
        self.lrelu = nn.LeakyReLU(negative_slope=alpha)
        self.pool = nn.MaxPool3d(kernel_size=2)
        self.dropout = nn.Dropout(dropout)
        _init_conv_he_uniform(self.conv1)
        _init_conv_he_uniform(self.conv2)

    def forward(self, x):
        conv1 = self.conv1(x)
        activ1 = self.lrelu(conv1)
        norm1 = self.norm(activ1)
        conv2 = self.conv2(norm1)
        activ2 = self.lrelu(conv2)
        norm2 = self.norm(activ2)
        pool = self.pool(norm2)
        drop = self.dropout(pool)
        return drop


class DecodeBlock(nn.Module):
    """Note: `self.norm` is a single shared GroupNorm module applied twice
    (see EncodeBlock docstring). `attention` is fixed per-instance (unlike
    the Keras version's `call(..., attention=False)` runtime kwarg) since
    PyTorch needs a static graph shape (the transpose conv's in_channels
    depends on whether the skip is concatenated (2*channels) or gated via
    AttnBlock (channels))."""

    def __init__(self, skip_channels, x_channels, channels=32, alpha=0.2, attention=False, y_dim=None):
        super().__init__()
        self.channels = channels
        self.attention = attention

        if attention:
            assert y_dim is not None, "y_dim is required when attention=True"
            # AttnBlock is built with `channels` (this block's own output channel
            # count), matching model.py's `self.attn = AttnBlock(channels=channels)`
            # exactly. attn_map*query then requires skip_channels == channels for
            # the elementwise multiply to broadcast -- true throughout the real
            # architecture by construction (each DecodeBlock's channel count is
            # set to match its skip connection), asserted here rather than
            # silently relying on that invariant.
            assert skip_channels == channels, (
                f"attention=True requires skip_channels ({skip_channels}) == channels ({channels})"
            )
            self.attn = AttnBlock(channels=channels, query_channels=skip_channels, key_channels=x_channels, y_dim=y_dim)
            transpose_in_channels = channels
        else:
            self.attn = None
            transpose_in_channels = skip_channels + x_channels

        self.transpose = nn.ConvTranspose3d(transpose_in_channels, channels, kernel_size=2, stride=2)
        self.conv = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(int(channels / 4), channels, eps=GROUP_NORM_EPS)
        self.lrelu = nn.LeakyReLU(negative_slope=alpha)
        _init_conv_he_uniform(self.transpose)
        _init_conv_he_uniform(self.conv)

    def forward(self, skip, x):
        if self.attention:
            attn = self.attn(skip, x)
        else:
            attn = torch.cat([skip, x], dim=1)
        transpose = self.transpose(attn)
        activ1 = self.lrelu(transpose)
        norm1 = self.norm(activ1)
        conv = self.conv(norm1)
        activ2 = self.lrelu(conv)
        norm2 = self.norm(activ2)
        return norm2


class UBlock(nn.Module):
    def __init__(self, in_channels, channels=32, alpha=0.2):
        super().__init__()
        out_channels = int(channels / 2)
        self.conv1 = nn.Conv3d(in_channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(int(channels / 4), channels, eps=GROUP_NORM_EPS)
        self.lrelu = nn.LeakyReLU(negative_slope=alpha)
        _init_conv_he_uniform(self.conv1)
        _init_conv_he_uniform(self.conv2)

    def forward(self, x):
        conv1 = self.conv1(x)
        activ1 = self.lrelu(conv1)
        norm1 = self.norm(activ1)
        conv2 = self.conv2(norm1)
        activ2 = self.lrelu(conv2)
        return activ2


class EncoderOnlyOutput(nn.Module):
    def __init__(self, in_channels, in_spatial_dims, channels=64, alpha=0.2):
        super().__init__()
        flat_dim = in_channels * in_spatial_dims[0] * in_spatial_dims[1] * in_spatial_dims[2]
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(flat_dim, channels)
        self.dense2 = nn.Linear(channels, 2)  # classifier
        self.lrelu = nn.LeakyReLU(negative_slope=alpha)
        _init_linear_he_uniform(self.dense1)
        _init_linear_he_uniform(self.dense2)

    def forward(self, x):
        # Keras's Flatten operates on channels-last (Z,X,Y,C) (C fastest-varying);
        # match that element order before flattening, since the converted Dense
        # weights (via convert_dense_kernel) assume it.
        x = x.permute(0, 2, 3, 4, 1)
        flatten = self.flatten(x)
        dense1 = self.dense1(flatten)
        activ1 = self.lrelu(dense1)
        dense2 = self.dense2(activ1)
        return F.softmax(dense2, dim=-1)


"""Build Model"""


class tUbeNet(nn.Module):
    def __init__(self, n_classes=2, input_dims=(64, 64, 64), dropout=0.3, alpha=0.2, attention=False, encoder_only=False):
        super().__init__()
        self.n_classes = n_classes
        self.input_dims = input_dims
        self.dropout = dropout
        self.alpha = alpha
        self.attention = attention
        self.encoder_only = encoder_only

        y_dim = input_dims[2]  # AttnBlock's `map` in_channels tracks the Y-axis spatial size at each stage

        self.encode1 = EncodeBlock(1, channels=32, alpha=alpha, dropout=dropout)
        self.encode2 = EncodeBlock(32, channels=64, alpha=alpha, dropout=dropout)
        self.encode3 = EncodeBlock(64, channels=128, alpha=alpha, dropout=dropout)
        self.encode4 = EncodeBlock(128, channels=256, alpha=alpha, dropout=dropout)
        self.encode5 = EncodeBlock(256, channels=512, alpha=alpha, dropout=dropout)

        self.ubottleneck = UBlock(512, channels=1024, alpha=alpha)  # outputs 512 channels (channels/2)

        if encoder_only:
            # block5/block6 (ubottleneck doesn't pool) sit at input/32 resolution (5 encode-stage poolings)
            bottleneck_spatial = tuple(d // 32 for d in input_dims)
            self.encoder_only_output = EncoderOnlyOutput(512, bottleneck_spatial, channels=64, alpha=alpha)
        else:
            # y_dim at each decode stage = spatial size of the skip connection (== x's, they always
            # match -- see AttnBlock/DecodeBlock docstrings) along axis Y at that stage. decode1
            # operates at input/32 (block5/block6 resolution); each subsequent stage's transpose
            # doubles resolution, matching the next (shallower) skip connection.
            self.decode1 = DecodeBlock(512, 512, channels=512, alpha=alpha, attention=attention, y_dim=y_dim // 32)
            self.decode2 = DecodeBlock(256, 512, channels=256, alpha=alpha, attention=attention, y_dim=y_dim // 16)
            self.decode3 = DecodeBlock(128, 256, channels=128, alpha=alpha, attention=attention, y_dim=y_dim // 8)
            self.decode4 = DecodeBlock(64, 128, channels=64, alpha=alpha, attention=attention, y_dim=y_dim // 4)
            self.decode5 = DecodeBlock(32, 64, channels=32, alpha=alpha, attention=attention, y_dim=y_dim // 2)
            self.classifier = nn.Conv3d(32, n_classes, kernel_size=1)
            _init_conv_he_uniform(self.classifier)

    def forward(self, x):
        # x: (N, 1, Z, X, Y)
        block1 = self.encode1(x)
        block2 = self.encode2(block1)
        block3 = self.encode3(block2)
        block4 = self.encode4(block3)
        block5 = self.encode5(block4)

        block6 = self.ubottleneck(block5)

        if self.encoder_only:
            return self.encoder_only_output(block6)

        upblock1 = self.decode1(block5, block6)
        upblock2 = self.decode2(block4, upblock1)
        upblock3 = self.decode3(block3, upblock2)
        upblock4 = self.decode4(block2, upblock3)
        upblock5 = self.decode5(block1, upblock4)

        return F.softmax(self.classifier(upblock5), dim=1)

    @torch.no_grad()
    def predict(self, x, verbose=0):
        """Drop-in adapter for tUbeNet_functions.predict_segmentation_dask's
        `model.predict(patch, verbose=0)` call site: numpy in, numpy out,
        NCDHW<->numpy(N,Z,X,Y,1)/(N,Z,X,Y,C) conversion handled here so the
        rest of that pipeline needs no framework-specific changes."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        # x arrives as (N,Z,X,Y,1) (channels-last, matching the original Keras
        # model.predict call site) -> (N,1,Z,X,Y)
        x_t = torch.as_tensor(x, dtype=torch.float32, device=device).permute(0, 4, 1, 2, 3)
        y_t = self.forward(x_t)  # (N, C, Z, X, Y)
        y = y_t.permute(0, 2, 3, 4, 1).cpu().numpy()  # -> (N,Z,X,Y,C) to match Keras's output layout
        if was_training:
            self.train()
        return y

    def save_weights(self, filename):
        """Mirrors model.py's model.save_weights(...) (a Keras Model method);
        here just a thin wrapper over torch.save(state_dict())."""
        torch.save(self.state_dict(), filename)

    def load_weights(self, filename=None, freeze_layers=0, fine_tune=False, map_location="cpu"):
        """Loads a PyTorch tUbeNet checkpoint (.pt, from save_weights) into
        this model in place.

        Mirrors model.py's tUbeNet.load_weights fine-tuning behaviour
        (replace the classifier for a new n_classes, freeze shallow layers)
        but implemented idiomatically for PyTorch rather than replicating
        Keras's dynamic layer-graph surgery: incompatible-shaped tensors
        (e.g. the classifier, when n_classes has changed) are simply skipped
        via load_state_dict(..., strict=False) and left at their freshly
        constructed (he_uniform) initialisation, and "freezing" sets
        requires_grad=False on a top-level submodule's parameters directly.

        `freeze_layers` counts top-level submodules in construction order
        (encode1, encode2, ..., ubottleneck, decode1, ...) -- an analogue of,
        not a literal match for, Keras's flat per-layer count.
        """
        if filename is None:
            raise ValueError("Model weights filename must be provided")
        if not os.path.isfile(filename):
            raise ValueError(f"Could not locate model weights file at {filename}")
        state_dict = torch.load(filename, map_location=map_location)

        if fine_tune:
            own_state = self.state_dict()
            compatible = {k: v for k, v in state_dict.items() if k in own_state and own_state[k].shape == v.shape}
            skipped = sorted(set(state_dict.keys()) - set(compatible.keys()))
            self.load_state_dict(compatible, strict=False)
            if skipped:
                print(f"Fine-tuning: {len(skipped)} checkpoint tensor(s) skipped due to shape mismatch "
                      f"(e.g. classifier resized for a new n_classes): {skipped}")

            for name, module in list(self.named_children())[:freeze_layers]:
                for p in module.parameters():
                    p.requires_grad = False
                print(f"Froze layer: {name}")
        else:
            self.load_state_dict(state_dict)

        self.eval()
        return self

    def load_encoder(self, filename=None, map_location="cpu"):
        """Loads an encoder-only checkpoint (from a model built with
        encoder_only=True) into this (full segmentation) model's matching
        encode1..encode5/ubottleneck submodules, leaving decode*/classifier
        at their freshly constructed initialisation.

        Mirrors model.py's tUbeNet.load_encoder, but since the encoder-only
        and full models share identical submodule names/shapes for
        encode1..encode5/ubottleneck, load_state_dict(..., strict=False)
        transfers exactly those tensors directly -- no manual per-layer copy
        loop (as the Keras version needs, since it must positionally index
        model.layers) is required.
        """
        if filename is None:
            raise ValueError("model weights filename must be provided")
        if not os.path.isfile(filename):
            raise ValueError(f"Could not locate encoder weights file at {filename}")
        encoder_state = torch.load(filename, map_location=map_location)
        own_state = self.state_dict()
        compatible = {k: v for k, v in encoder_state.items() if k in own_state and own_state[k].shape == v.shape}
        self.load_state_dict(compatible, strict=False)
        print(f"Loaded {len(compatible)} encoder parameter tensor(s) from {filename}")
        return self

    def select_loss(self, loss_name, class_weights=None):
        """select loss from custom losses -- mirrors model.py's tUbeNet.selectLoss"""
        if loss_name == 'WCCE':
            if class_weights is None:
                print("No class weights provided, using unweighted categorical crossentropy")
                return lambda y_true, y_pred: metrics.categorical_crossentropy(y_true, y_pred, axis=1)
            elif len(class_weights) != self.n_classes:
                print("Number of class weights does not match number of classes, using unweighted categorical crossentropy")
                return lambda y_true, y_pred: metrics.categorical_crossentropy(y_true, y_pred, axis=1)
            else:
                return partial(metrics.weighted_crossentropy, weights=class_weights, axis=1)
        elif loss_name == 'DICE BCE':
            if self.n_classes == 2:
                return partial(metrics.diceBCELoss, smooth=1e-6, axis=1)
            else:
                print("DICE BCE can only be used with binary labels. Using DICE CE instead.")
                return partial(metrics.diceCELoss, smooth=1e-6, axis=1)
        elif loss_name == 'DICE CE':
            return partial(metrics.diceCELoss, smooth=1e-6, axis=1)
        elif loss_name == 'focal':
            return partial(metrics.categorical_focal_crossentropy, alpha=0.2, gamma=5, axis=1)
        else:
            print('Loss not recognised, using categorical crossentropy')
            return lambda y_true, y_pred: metrics.categorical_crossentropy(y_true, y_pred, axis=1)
