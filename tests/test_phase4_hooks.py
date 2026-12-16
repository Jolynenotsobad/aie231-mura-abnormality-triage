"""Tests for Phase 4 Tech Lead config/CLI hooks (ablations, body-part eval, test split)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    EVAL_DIR,
    TEST_EVAL_DIR,
    evaluate_by_body_part,
    resolve_eval_paths,
    sweep_thresholds,
)
from src.train import _build_keras_model, apply_cli_overrides, build_arg_parser


def test_train_cli_phase4_overrides():
    """New Phase 4 CLI flags cleanly override config keys including 0.0 dropout."""
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--config",
            "configs/exp_custom_cnn.yaml",
            "--dropout",
            "0.0",
            "--activation",
            "tanh",
            "--dense-units",
            "128",
            "--filters",
            "16,32,64",
            "--no-augment",
            "--save-path",
            "models/ablation_run.keras",
        ]
    )
    cfg = {
        "training": {"epochs": 5, "learning_rate": 0.001},
        "augmentation": {"enabled": True},
        "model": {"name": "custom_cnn", "dropout_rate": 0.3},
    }
    updated = apply_cli_overrides(cfg, args)

    assert updated["augmentation"]["enabled"] is False
    assert updated["model"]["dropout_rate"] == pytest.approx(0.0)
    assert updated["model"]["activation"] == "tanh"
    assert updated["model"]["dense_units"] == 128
    assert updated["model"]["filters"] == [16, 32, 64]
    assert updated["model"]["save_path"] == "models/ablation_run.keras"

    # Passing --run-id without --save-path auto-derives a unique checkpoint path
    args_auto = parser.parse_args(["--config", "configs/exp_custom_cnn.yaml", "--run-id", "final_seed123"])
    cfg_auto = {"model": {"name": "custom_cnn", "save_path": "models/model_a.keras"}}
    apply_cli_overrides(cfg_auto, args_auto)
    assert cfg_auto["model"]["save_path"] == "models/final_seed123.keras"

    # Empty or non-positive --filters raises ValueError
    with pytest.raises(ValueError):
        apply_cli_overrides({}, parser.parse_args(["--filters", ""]))
    with pytest.raises(ValueError):
        apply_cli_overrides({}, parser.parse_args(["--filters", "32,0"]))


def test_evaluate_by_body_part_and_threshold_sweep():
    """Body-part breakdown and threshold sweep return expected structured metrics."""
    # Deliberately use non-unique index values to verify safe positional indexing
    df = pd.DataFrame(
        {
            "body_part": ["XR_ELBOW", "XR_ELBOW", "XR_WRIST", "XR_WRIST"],
            "study_id": ["s1", "s2", "s3", "s4"],
            "label": [0, 1, 0, 1],
        },
        index=[0, 0, 1, 1],
    )
    probs = np.array([0.2, 0.8, 0.4, 0.9])

    by_part = evaluate_by_body_part(df, probs, threshold=0.5)
    assert set(by_part.keys()) == {"XR_ELBOW", "XR_WRIST"}
    assert by_part["XR_ELBOW"]["accuracy"] == pytest.approx(1.0)
    assert by_part["XR_WRIST"]["n_studies"] == 2
    assert "study_level" in by_part["XR_WRIST"]

    table = sweep_thresholds(df["label"].values, probs, thresholds=(0.3, 0.5, 0.85))
    assert list(table["threshold"]) == [0.3, 0.5, 0.85]
    assert {"accuracy", "normal_recall", "recall", "kappa", "auc"} <= set(table.columns)
    # Lowering threshold to 0.3 increases false positives (0.4 -> 1) so normal_recall drops
    assert table.loc[table["threshold"] == 0.3, "normal_recall"].iloc[0] == pytest.approx(0.5)
    assert table.loc[table["threshold"] == 0.5, "accuracy"].iloc[0] == pytest.approx(1.0)


def test_resolve_eval_paths_separates_val_and_test():
    """Held-out test outputs stay isolated from validation results."""
    val_dir, val_csv = resolve_eval_paths("val", "final_model")
    test_dir, test_csv = resolve_eval_paths("test", "final_model")

    assert val_dir == os.path.join(EVAL_DIR, "final_model")
    assert val_csv == os.path.join(EVAL_DIR, "val_results.csv")
    assert test_dir == os.path.join(TEST_EVAL_DIR, "final_model")
    assert test_csv == os.path.join(TEST_EVAL_DIR, "test_results.csv")

    with pytest.raises(ValueError):
        resolve_eval_paths("train", "x")


def test_model_a_phase4_config_hooks():
    """Model A honors custom filters, dense_units, dropout_rate=0.0, and activation."""
    pytest.importorskip("tensorflow")
    from src.models import build_model_a

    cfg = {
        "image": {"target_size": [64, 64]},
        "seed": 7,
        "model": {
            "name": "custom_cnn",
            "filters": [16, 32, 64],
            "dense_units": 32,
            "dropout_rate": 0.0,
            "activation": "tanh",
        },
    }
    model = _build_keras_model(build_model_a, cfg)
    assert model.get_layer("drop_head").rate == pytest.approx(0.0)
    assert model.get_layer("fc_hidden").units == 32
    assert model.get_layer("fc_hidden").activation.__name__ == "tanh"
    assert any(layer.name == "tanh_block1" for layer in model.layers)
    assert not any(layer.name == "conv_block4" for layer in model.layers)


def test_model_b_activation_and_zero_dropout_hooks():
    """ResNet-50 head honors activation, dense_units, and dropout_rate=0.0."""
    pytest.importorskip("tensorflow")
    from src.models import build_model_b

    cfg = {
        "image": {"target_size": [64, 64]},
        "model": {
            "name": "resnet50_frozen",
            "weights": None,
            "dense_units": 128,
            "dropout_rate": 0.0,
            "activation": "sigmoid",
        },
    }
    model = _build_keras_model(build_model_b, cfg)
    assert model.get_layer("fc").units == 128
    assert model.get_layer("fc").activation.__name__ == "sigmoid"
    assert model.get_layer("dropout").rate == pytest.approx(0.0)
