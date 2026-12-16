"""Tests for the experiment logger and learning-curve plotter (Member 5)."""

from __future__ import annotations

import csv
import json
import os
import tempfile

import matplotlib

matplotlib.use("Agg")

from src.logger import LOG_COLUMNS, log_experiment, plot_training_curves
from src.train import NN_LOG_FIELDS, _log_nn_run, _save_learning_curves


def test_log_columns_match_train_schema():
    """Logger columns must match src.train.NN_LOG_FIELDS in order."""
    assert LOG_COLUMNS == NN_LOG_FIELDS


def test_log_experiment_creates_and_appends(monkeypatch, tmp_path):
    """log_experiment writes header once, appends rows, and handles bare filenames."""
    monkeypatch.chdir(tmp_path)
    bare_log = "log.csv"

    out1 = log_experiment(
        run_id="run_01",
        author="Member 5",
        model_name="custom_cnn",
        hyperparameters={"optimizer": "adam", "lr": 0.001},
        seed=42,
        training_time_sec=12.345,
        param_count=406369,
        train_loss=0.61234,
        train_metric=0.65432,
        val_loss=0.59876,
        val_metric=0.67891,
        log_path=bare_log,
    )
    assert out1 == bare_log

    nested_log = os.path.join("nested", "exp.csv")
    log_experiment(
        run_id="run_02",
        author="Member 5",
        model_name="custom_cnn",
        hyperparameters={"optimizer": "sgd", "lr": 0.01},
        seed=42,
        training_time_sec=9.5,
        param_count=406369,
        train_loss=0.69,
        train_metric=0.59,
        val_loss=0.68,
        val_metric=0.60,
        log_path=nested_log,
    )

    with open(bare_log, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert list(rows[0].keys()) == LOG_COLUMNS
    assert rows[0]["run_id"] == "run_01"
    assert json.loads(rows[0]["hyperparameters"]) == {"optimizer": "adam", "lr": 0.001}
    assert rows[0]["training_time"] == "12.35"
    assert rows[0]["val_metric"] == "0.6789"

    with open(nested_log, "r", encoding="utf-8", newline="") as f:
        nested_rows = list(csv.DictReader(f))
    assert len(nested_rows) == 1
    assert nested_rows[0]["run_id"] == "run_02"


def test_plot_training_curves_saves_headless(monkeypatch, tmp_path):
    """plot_training_curves saves PNGs for both bare and nested paths without showing GUI."""
    monkeypatch.chdir(tmp_path)
    history = {
        "loss": [0.70, 0.65, 0.61],
        "val_loss": [0.69, 0.66, 0.63],
        "accuracy": [0.55, 0.61, 0.64],
        "val_accuracy": [0.58, 0.60, 0.62],
    }

    bare_png = "curves.png"
    nested_png = os.path.join("plots", "curves_run1.png")

    plot_training_curves(history, title="Model A", metric_key="accuracy", save_path=bare_png)
    plot_training_curves(history, title="Model A", metric_key="accuracy", save_path=nested_png)

    assert os.path.isfile(bare_png) and os.path.getsize(bare_png) > 0
    assert os.path.isfile(nested_png) and os.path.getsize(nested_png) > 0


def test_train_delegates_to_src_logger():
    """src.train hooks invoke src.logger cleanly without ImportError."""
    with tempfile.TemporaryDirectory() as tmp:
        log_path = os.path.join(tmp, "experiments", "log.csv")
        png_path = os.path.join(tmp, "experiments", "curves.png")

        returned = _log_nn_run(
            run_id="smoke_logger",
            author="CI",
            model_name="custom_cnn",
            hyperparameters={"optimizer": "adam", "lr": 1e-3},
            seed=42,
            training_time_sec=1.0,
            param_count=100,
            train_loss=0.7,
            train_metric=0.5,
            val_loss=0.69,
            val_metric=0.52,
            log_path=log_path,
        )
        assert returned == log_path
        assert os.path.isfile(log_path)

        _save_learning_curves(
            {"loss": [0.7, 0.6], "val_loss": [0.7, 0.65], "accuracy": [0.5, 0.6], "val_accuracy": [0.5, 0.55]},
            title="smoke",
            save_path=png_path,
        )
        assert os.path.isfile(png_path) and os.path.getsize(png_path) > 0
