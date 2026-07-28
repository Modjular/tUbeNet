#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  3 16:21:26 2025

@author: natalie
"""

# Import libraries
import os
import pickle
import datetime
import argparse

import torch
from torch.utils.tensorboard import SummaryWriter

from model_torch import tUbeNet
import tUbeNet_functions as tube
import tUbeNet_metrics_torch as metrics
from tUbeNet_classes import DataDir
from tUbeNet_classes_torch import VesselPatchDataset, log_scalars, log_image_preview, log_filter_grid


def _load_data_dir(headers_path):
    """Loads pickled DataHeader files from `headers_path` into a DataDir."""
    header_filenames = [f for f in os.listdir(headers_path) if os.path.isfile(os.path.join(headers_path, f))]
    headers = []
    try:
        for file in header_filenames:  # Iterate through header files
            file = os.path.join(headers_path, file)
            with open(file, "rb") as f:
                data_header = pickle.load(f)  # Unpickle DataHeader object
            headers.append(data_header)  # Add to list of headers
    except FileNotFoundError:
        print(f"Unable to load data header files from {headers_path}")

    data_dir = DataDir([], image_dims=[], image_filenames=[], label_filenames=[], data_type=[], exclude_region=[])
    for header in headers:
        data_dir.list_IDs.append(header.ID)
        data_dir.image_dims.append(header.image_dims)
        data_dir.image_filenames.append(header.image_filename)
        data_dir.label_filenames.append(header.label_filename)
        data_dir.data_type.append('float32')
        data_dir.exclude_region.append((None, None, None))  # region to be left out of training for use as validation data (under development)
    return data_dir


def compute_accuracy(y_true, y_pred, axis=1):
    """Categorical accuracy: fraction of voxels where argmax(y_true)==argmax(y_pred)."""
    return (torch.argmax(y_true, dim=axis) == torch.argmax(y_pred, dim=axis)).to(torch.float32).mean()


def run_epoch(model, generator, loss_fn, optimizer, steps, device, n_classes, train):
    """Runs `steps` batches through `model`, optionally updating weights.

    Replaces Keras's model.fit()/model.evaluate() for one epoch: forward,
    loss, (if training) backward + optimizer step, and accumulates the same
    metrics train.py used to request from Keras (accuracy, recall,
    precision, macro dice). `recall`/`precision` here are the tUbeNet_metrics
    pos_class=1 formulation (see tUbeNet_metrics_torch.py), used as a
    documented stand-in for Keras's built-in 'recall'/'precision' string
    metrics (which train.py originally passed to model.compile) -- these are
    purely informational logging metrics, not used for the checkpoint
    decision, so exact replication of Keras's built-in Metric semantics
    isn't required.
    """
    model.train(train)
    totals = {"loss": 0.0, "accuracy": 0.0, "recall": 0.0, "precision": 0.0}
    dice_metric = metrics.MacroDice(n_classes=n_classes)

    for step in range(steps):
        X, y = generator[step % len(generator)]
        X, y = X.to(device), y.to(device)

        with torch.set_grad_enabled(train):
            pred = model(X)
            loss = loss_fn(y, pred).mean()
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        totals["loss"] += loss.item()
        totals["accuracy"] += compute_accuracy(y, pred).item()
        totals["recall"] += metrics.recall(y, pred, pos_class=1).item()
        totals["precision"] += metrics.precision(y, pred, pos_class=1).item()
        dice_metric.update(y.detach(), pred.detach())

    logs = {k: v / steps for k, v in totals.items()}
    logs["macro_dice"] = dice_metric.compute().item()
    return logs


def main(args):
    """Set parameters and file paths:"""
    # Model paramters
    volume_dims = args.volume_dims
    n_epochs = args.n_epochs
    steps_per_epoch = args.steps_per_epoch
    batch_size = args.batch_size
    dataset_weighting = args.dataset_weighting
    loss = args.loss
    lr0 = args.lr0
    class_weights = args.class_weights
    n_classes = args.n_classes  # TO DO expand to handel multi-class case

    # Training and prediction options
    fine_tune = args.fine_tune
    binary_output = args.binary_output
    augment = args.no_augment
    attention = args.attention

    """ Paths and filenames """
    # Training data
    data_headers = args.data_headers

    # Validation data
    val_headers = args.val_headers

    # Model
    model_path = args.model_path
    model_weights_file = args.model_weights_file

    # Image output
    output_path = args.output_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------------------------------------------------------------------------------------------------------------------------------
    """ Create Data Directory"""
    data_dir = _load_data_dir(data_headers)

    """ Create Data Generator """
    generator = VesselPatchDataset(
        data_dir, batch_size=batch_size, volume_dims=volume_dims, n_classes=n_classes,
        dataset_weighting=dataset_weighting, augment=augment, shuffle=False,
    )

    """ Load or Build Model """
    model = tUbeNet(n_classes=n_classes, input_dims=volume_dims, attention=attention).to(device)

    if model_weights_file is not None:
        # Load exisiting model with or without fine tuning adjustment (fine tuning -> classifier replaced and first 6 layers frozen)
        if not os.path.isfile(model_weights_file):
            if os.path.isfile(os.path.join(model_path, model_weights_file)):
                model_weights_file = os.path.join(model_path, model_weights_file)
            else:
                raise FileNotFoundError("Could not locate model weights file at {}".format(model_weights_file))

        model.load_weights(filename=model_weights_file, freeze_layers=6, fine_tune=fine_tune)
        model.to(device)

    loss_fn = model.select_loss(loss, class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr0)

    """ Train and save model """

    # Create folder for log files
    date = datetime.datetime.now()
    checkpoint_path = os.path.join(model_path, "{}_model_checkpoint.pt".format(date.strftime("%d%m%y")))
    log_dir = os.path.join(model_path, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    writer = SummaryWriter(log_dir=log_dir)

    # Create directory of validation data
    val_generator = None
    val_dir = None
    if val_headers is not None:
        val_dir = _load_data_dir(val_headers)
        val_generator = VesselPatchDataset(
            val_dir, batch_size=batch_size, volume_dims=volume_dims, n_classes=n_classes,
            dataset_weighting=None, augment=False, shuffle=False,
        )

    monitored_metric = 'val_loss' if val_generator is not None else 'loss'
    # Lower loss is better -- Keras's original ModelCheckpoint(..., mode='max') was
    # backwards for a loss metric (it would keep the checkpoint with the *highest*
    # loss); fixed here rather than replicated, since that's a bug, not intended
    # behaviour worth preserving.
    best_metric = float('inf')

    for epoch in range(n_epochs):
        logs = run_epoch(model, generator, loss_fn, optimizer, steps_per_epoch, device, n_classes, train=True)

        if val_generator is not None:
            val_logs = run_epoch(model, val_generator, loss_fn, optimizer, 5, device, n_classes, train=False)
            for k, v in val_logs.items():
                logs[f"val_{k}"] = v

        print(f"Epoch {epoch + 1}/{n_epochs}: " + ", ".join(f"{k}={v:.4f}" for k, v in logs.items()))

        log_scalars(writer, logs, epoch)
        log_image_preview(writer, model, generator, epoch)
        log_filter_grid(writer, model, epoch)

        current_metric = logs.get(monitored_metric)
        if current_metric is not None and current_metric < best_metric:
            best_metric = current_metric
            model.save_weights(checkpoint_path)
            print(f"Checkpoint saved (best {monitored_metric}={best_metric:.4f}) to {checkpoint_path}")

    # SAVE MODEL
    model.save_weights(os.path.join(model_path, "{}_trained_model.pt".format(date.strftime("%d%m%y"))))

    """ Plot ROC """
    # Evaluate model on validation data
    if val_headers is not None:
        model.eval()
        validation_metrics = tube.roc_analysis(
            model, val_dir, volume_dims=volume_dims, n_classes=n_classes, output_path=output_path
        )


def parse_dims(values):
    """Parse volume dimensions: allow either one int (isotropic) or three ints (anisotropic)."""
    if len(values) == 1:
        return (values[0], values[0], values[0])
    elif len(values) == 3:
        return tuple(values)
    else:
        raise argparse.ArgumentTypeError(
            "volume_dims must be either a single value (e.g. --volume_dims 64) "
            "or three values (e.g. --volume_dims 64 64 32).")


def build_parser():
    parser = argparse.ArgumentParser(description="Train TubeNet model.")

    # Data paths
    parser.add_argument("--data_headers", type=str, required=True,
                        help="Path to directory containing training header files.")
    parser.add_argument("--val_headers", type=str, default=None,
                        help="Path to directory containing validation header files (optional).")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Directory where trained model will be saved.")
    parser.add_argument("--model_weights_file", type=str, default=None,
                        help="Filename for pre-trained model weights (ending .h5 or .weights.h5). "
                        "If unset, the model will be trained from scratch.")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Directory where predictions/analysis outputs will be saved.")

    # Model parameters
    parser.add_argument("--volume_dims", type=int, nargs="+", default=[64, 64, 64],
                        help="Volume dimensions passed to CNN. Provide 1 value (isotropic) or 3 values (anisotropic).")
    parser.add_argument("--n_epochs", type=int, default=100,
                        help="Number of epochs for training.")
    parser.add_argument("--steps_per_epoch", type=int, default=100,
                        help="Number of batches generated per epoch.")
    parser.add_argument("--batch_size", type=int, default=6,
                        help="Batch size.")
    parser.add_argument("--dataset_weighting", type=float, nargs="+", default=None,
                        help="Relative weighting when pulling training data from multiple datasets.")
    parser.add_argument("--loss", type=str, default="DICE BCE",
                        choices=["DICE BCE", "focal", "WCCE", "DICE CE"],
                        help="Loss function.")
    parser.add_argument("--lr0", type=float, default=1e-3,
                        help="Initial learning rate.")
    parser.add_argument("--class_weights", type=float, nargs='+', default=None,
                        help="Relative class weights given as a list (e.g. background, vessels -> (0, 1)).")
    parser.add_argument("--n_classes", type=int, default=2,
                        help="Number of classes to predict. Ensure this is the same for all data included in training.")
    parser.add_argument("--no_augment", action="store_false",
                        help="Disable data augmentation.")
    parser.add_argument("--attention", action="store_true",
                        help="Enable attention mechanism in model (experimental).")

    # Training options
    parser.add_argument("--fine_tune", action="store_true",
                        help="Enable fine-tuning by freezing shallow layers.")
    parser.add_argument("--binary_output", action="store_true",
                        help="Save predictions as binary image instead of softmax.")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.volume_dims = parse_dims(args.volume_dims)
    main(args)
