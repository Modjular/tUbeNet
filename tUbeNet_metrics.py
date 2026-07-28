# -*- coding: utf-8 -*-
"""tUbeNet 3D
U-Net based CNN for vessel segmentation

PyTorch implementation (originally developed as TensorFlow/Keras by Natalie
Holroyd, UCL; see legacy_tf/tUbeNet_metrics.py for the archived TF version).

Numerically matches Keras 3 (TF backend) losses, including the
renormalise-then-clip behaviour of
`keras.losses.categorical_crossentropy`/`categorical_focal_crossentropy` and
the clip-then-mean behaviour of `keras.losses.binary_crossentropy` (see
keras.src.backend.tensorflow.nn.categorical_crossentropy/binary_crossentropy).

All functions default to `axis=1` (channels-first, matching PyTorch's native
NCDHW tensor layout for the tUbeNet model), unlike the archived TensorFlow
module which always used channels-last (axis=-1). Pass `axis=-1` explicitly
to operate on channels-last tensors instead.
"""
import torch

# Matches tf.keras.backend.epsilon() default
EPSILON = 1e-7


# ---------------------------------------------------------------------------
# Crossentropy primitives (ported from Keras 3's TF-backend nn ops)
# ---------------------------------------------------------------------------
def categorical_crossentropy(y_true, y_pred, axis=1):
    """Matches keras.losses.categorical_crossentropy(from_logits=False):
    renormalise y_pred to sum to 1 along `axis`, clip, then -sum(y_true*log(y_pred))."""
    y_pred = y_pred / torch.sum(y_pred, dim=axis, keepdim=True)
    y_pred = torch.clamp(y_pred, EPSILON, 1.0 - EPSILON)
    return -torch.sum(y_true * torch.log(y_pred), dim=axis)


def binary_crossentropy(y_true, y_pred, axis=1):
    """Matches keras.losses.binary_crossentropy(from_logits=False):
    clip y_pred, compute elementwise bce, then mean over `axis`."""
    y_pred = torch.clamp(y_pred, EPSILON, 1.0 - EPSILON)
    bce = y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred)
    bce = -bce
    return torch.mean(bce, dim=axis)


def categorical_focal_crossentropy(y_true, y_pred, alpha=0.2, gamma=5.0, axis=1):
    """Matches keras.losses.categorical_focal_crossentropy(alpha=0.2, gamma=5)
    as used by tUbeNet's 'focal' loss option (model.py selectLoss)."""
    output = y_pred / torch.sum(y_pred, dim=axis, keepdim=True)
    output = torch.clamp(output, EPSILON, 1.0 - EPSILON)
    cce = -y_true * torch.log(output)
    modulating_factor = torch.pow(1.0 - output, gamma)
    weighting_factor = modulating_factor * alpha
    focal_cce = weighting_factor * cce
    return torch.sum(focal_cce, dim=axis)


# ---------------------------------------------------------------------------
# Custom metrics
# ---------------------------------------------------------------------------
def precision(y_true, y_pred, pos_class=1, axis=1):
    yt = y_true.select(axis, pos_class)
    yp = y_pred.select(axis, pos_class)
    true_positives = torch.sum(torch.round(torch.clamp(yt * yp, 0, 1)))
    predicted_positives = torch.sum(torch.round(torch.clamp(yp, 0, 1)))
    return true_positives / (predicted_positives + EPSILON)


def recall(y_true, y_pred, pos_class=1, axis=1):
    yt = y_true.select(axis, pos_class)
    yp = y_pred.select(axis, pos_class)
    true_positives = torch.sum(torch.round(torch.clamp(yt * yp, 0, 1)))
    possible_positives = torch.sum(torch.round(torch.clamp(yt, 0, 1)))
    return true_positives / (possible_positives + EPSILON)


def dice(y_true, y_pred, pos_class=1, smooth=1e-6, axis=1):
    y_pred = y_pred.float()
    y_true = y_true.float()
    P = precision(y_true, y_pred, pos_class=pos_class, axis=axis)
    R = recall(y_true, y_pred, pos_class=pos_class, axis=axis)
    return (2 * (P * R) + smooth) / (P + R + smooth)


def softDice(y_true, y_pred, smooth=1e-6, axis=1):
    """Per-class soft dice: reduces over every axis except the class axis."""
    reduce_dims = tuple(d for d in range(y_pred.dim()) if d != (axis % y_pred.dim()))
    intersection = torch.sum(y_true * y_pred, dim=reduce_dims)
    denominator = torch.sum(y_true + y_pred, dim=reduce_dims)
    return (2 * intersection + smooth) / (denominator + smooth)


class MacroDice:
    """Macro-averaged DICE metric for multi-class segmentation.

    Inputs:
      - y_true one-hot encoded, class axis at `axis` (default 1, i.e. (B,C,...))
      - y_pred probabilities (softmax), same shape as y_true

    ignore_background=True means the DICE score for the background class (0)
    is excluded from the average.

    Stateful accumulator with an explicit update()/compute()/reset() interface
    (unlike the original tf.keras.metrics.Metric subclass, whose reset_states()
    referenced an undefined self.union attribute -- a bug, not behaviour worth
    preserving; see tUbeNet_metrics.py MacroDice.reset_states).
    """

    def __init__(self, n_classes, ignore_background=False, smooth=1e-6, axis=1):
        self.n_classes = n_classes
        self.ignore_background = ignore_background
        self.smooth = smooth
        self.axis = axis

        if ignore_background:
            self.class_ids = torch.arange(1, n_classes)
        else:
            self.class_ids = torch.arange(0, n_classes)

        self.reset()

    def reset(self):
        self.intersection = torch.zeros(self.n_classes)
        self.denominator = torch.zeros(self.n_classes)

    def update(self, y_true, y_pred):
        y_pred = y_pred.float()
        y_true = y_true.float()
        reduce_dims = tuple(d for d in range(y_pred.dim()) if d != (self.axis % y_pred.dim()))

        intersection = torch.sum(y_true * y_pred, dim=reduce_dims)
        denominator = torch.sum(y_true + y_pred, dim=reduce_dims)

        self.intersection += intersection.detach().cpu()
        self.denominator += denominator.detach().cpu()

    def compute(self):
        dice_per_class = (2.0 * self.intersection + self.smooth) / (self.denominator + self.smooth)
        dice_included = dice_per_class[self.class_ids]
        return torch.mean(dice_included)


# ---------------------------------------------------------------------------
# Custom losses
# ---------------------------------------------------------------------------
def weighted_crossentropy(y_true, y_pred, weights, axis=1):
    """Custom loss function - weighted to address class imbalance"""
    weights_t = torch.as_tensor(weights, dtype=y_pred.dtype, device=y_pred.device)
    shape = [1] * y_pred.dim()
    shape[axis] = -1
    weights_t = weights_t.reshape(shape)

    weight_mask = y_true * weights_t
    weight_mask = torch.sum(weight_mask, dim=axis)

    return categorical_crossentropy(y_true, y_pred, axis=axis) * weight_mask


def diceCELoss(y_true, y_pred, smooth=1e-6, axis=1):
    """Custom loss function - calculates categorical crossentropy and mean soft dice across all classes"""
    y_pred = y_pred.float()
    y_true = y_true.float()

    CE = categorical_crossentropy(y_true, y_pred, axis=axis)

    dice_classwise = softDice(y_true, y_pred, smooth=smooth, axis=axis)
    meanDice = torch.mean(dice_classwise)

    return (CE + (1 - meanDice)) / 2


def diceBCELoss(y_true, y_pred, smooth=1e-6, axis=1):
    """Custom loss function - calculates categorical crossentropy and mean soft dice across all classes"""
    BCE = binary_crossentropy(y_true, y_pred, axis=axis)
    dice_loss = 1 - dice(y_true, y_pred, smooth=smooth, axis=axis)
    return (BCE + dice_loss) / 2
