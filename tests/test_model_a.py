"""Tests for Model A (CustomCNN) architecture and parameter counts (Checkpoint 3)."""

from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.data import load_config
from src.models import CustomCNN, build_model_a
from src.param_count import param_table, summarize


def test_model_a_architecture_and_parameter_counts():
    """Model A matches the exact layer parameter counts documented in report/models_b_c.md."""
    cfg = load_config("configs/exp_custom_cnn.yaml")
    model = build_model_a(cfg=cfg)

    assert model.output_shape == (None, 1)
    assert model.count_params() == 406_369

    table = param_table(model)
    totals = summarize(model, table)
    assert totals["all_layers_match"]
    assert totals["my_total"] == 406_369
    assert totals["my_trainable"] == 405_409
    assert totals["my_non_trainable"] == 960


def test_model_a_forward_pass_and_dropout_config():
    """CustomCNN accepts custom dropout/input size and outputs probabilities in [0, 1]."""
    model = CustomCNN(input_shape=(64, 64, 3), dropout_rate=0.4, seed=7).get_model()
    assert model.get_layer("drop_head").rate == pytest.approx(0.4)
    x = np.random.rand(2, 64, 64, 3).astype("float32")
    preds = model.predict(x, verbose=0)
    assert preds.shape == (2, 1)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
