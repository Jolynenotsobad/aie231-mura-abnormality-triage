"""
logger.py — Experiment tracking and learning-curve plotting utilities for MURA triage.

Appends neural network run metadata and final train/validation metrics to
``experiments/log.csv`` and generates side-by-side training vs validation loss and
metric curves for diagnosing overfitting or underfitting.

Authors: Team — Experimentation Engineer work package.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any, Optional

import matplotlib.pyplot as plt

LOG_COLUMNS = [
    "run_id",
    "date",
    "author",
    "model",
    "hyperparameters",
    "seed",
    "training_time",
    "parameters",
    "train_loss",
    "train_metric",
    "val_loss",
    "val_metric",
]


def log_experiment(
    run_id: str,
    author: str,
    model_name: str,
    hyperparameters: dict[str, Any] | str,
    seed: int,
    training_time_sec: float,
    param_count: int,
    train_loss: float,
    train_metric: float,
    val_loss: float,
    val_metric: float,
    log_path: str = "experiments/log.csv",
) -> str:
    """Append a single experiment run to a CSV log file.

    Creates parent directories and writes the CSV header automatically when the
    target file does not yet exist or is empty.
    """
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    needs_header = not os.path.isfile(log_path) or os.path.getsize(log_path) == 0
    hparams_str = (
        hyperparameters
        if isinstance(hyperparameters, str)
        else json.dumps(hyperparameters, ensure_ascii=False)
    )

    row = {
        "run_id": run_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "author": author,
        "model": model_name,
        "hyperparameters": hparams_str,
        "seed": int(seed),
        "training_time": round(float(training_time_sec), 2),
        "parameters": int(param_count),
        "train_loss": round(float(train_loss), 4),
        "train_metric": round(float(train_metric), 4),
        "val_loss": round(float(val_loss), 4),
        "val_metric": round(float(val_metric), 4),
    }

    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)

    return log_path


def plot_training_curves(
    history_dict: dict[str, list[float]],
    title: str = "Training vs Validation Curves",
    metric_key: str = "accuracy",
    save_path: Optional[str] = None,
    show: bool = False,
):
    """Plot training vs validation loss and metric curves side by side.

    Parameters
    ----------
    history_dict : dict
        Mapping of Keras ``History.history`` keys (``loss``, ``val_loss``,
        ``<metric_key>``, ``val_<metric_key>``) to per-epoch sequences.
    title : str
        Figure title prefix.
    metric_key : str
        Name of the tracked metric in ``history_dict`` (default ``"accuracy"``).
    save_path : str, optional
        Output PNG file path. Parent directories are created automatically.
    show : bool
        If True, display the figure interactively via ``plt.show()``; otherwise
        close it after saving so CLI/CI runs do not block or leak figures.
    """
    n_epochs = len(history_dict.get("loss") or history_dict.get(metric_key) or [])
    epochs = list(range(1, n_epochs + 1))
    val_metric_key = f"val_{metric_key}"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if "loss" in history_dict:
        axes[0].plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    if axes[0].has_data():
        axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    if metric_key in history_dict:
        axes[1].plot(
            epochs,
            history_dict[metric_key],
            marker="o",
            label=f"Train {metric_key.capitalize()}",
        )
    if val_metric_key in history_dict:
        axes[1].plot(
            epochs,
            history_dict[val_metric_key],
            marker="s",
            label=f"Val {metric_key.capitalize()}",
        )
    axes[1].set_title(f"{title} - {metric_key.capitalize()}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(metric_key.capitalize())
    if axes[1].has_data():
        axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
