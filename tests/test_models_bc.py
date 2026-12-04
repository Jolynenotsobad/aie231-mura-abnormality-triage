"""Tests for Models B and C, the parameter count table and the GradientTape step (Checkpoint 3)."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
keras = tf.keras

from src.data import load_config
from src.models import build_model_b, build_model_c, compile_model
from src.param_count import param_table, summarize


def _cfg(name="exp_resnet50_finetune.yaml", size=64):
    cfg = load_config(os.path.join("configs", name))
    cfg["image"]["target_size"] = [size, size]
    cfg["model"]["weights"] = None  # no download in tests
    return cfg


def _n(weights):
    return int(sum(np.prod(w.shape) for w in weights))


def test_model_b_only_head_trainable():
    model = build_model_b(_cfg("exp_resnet50_frozen.yaml"))
    assert model.output_shape == (None, 1)
    # Dense(2048 -> 256) + Dense(256 -> 1)
    assert _n(model.trainable_weights) == (2048 + 1) * 256 + (256 + 1) * 1
    assert model.count_params() == 24_112_513


def test_model_c_unfreezes_conv5_only():
    model = build_model_c(_cfg())
    base = model.get_layer("resnet50")
    trainable = [l.name for l in base.layers if l.trainable and l.weights]

    assert trainable and all(name.startswith("conv5") for name in trainable)
    assert not any(isinstance(base.get_layer(n), keras.layers.BatchNormalization) for n in trainable)
    assert _n(model.trainable_weights) == 15_478_273


def test_model_c_copies_model_b_weights():
    b = build_model_b(_cfg("exp_resnet50_frozen.yaml"))
    c = build_model_c(_cfg(), weights_from=b)
    assert all(np.allclose(w1, w2) for w1, w2 in zip(b.get_weights(), c.get_weights()))


def test_dropout_rate_from_config():
    cfg = _cfg("exp_resnet50_frozen.yaml")
    cfg["model"]["dropout_rate"] = 0.3
    assert build_model_b(cfg).get_layer("dropout").rate == pytest.approx(0.3)


def test_model_c_init_from_config():
    b = build_model_b(_cfg("exp_resnet50_frozen.yaml"))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model_b.keras")
        b.save(path)
        cfg = _cfg()
        cfg["model"]["init_from"] = path
        c = build_model_c(cfg)
    assert np.allclose(b.get_layer("fc").kernel.numpy(), c.get_layer("fc").kernel.numpy())


def test_preprocessing_matches_resnet_preprocess_input():
    model = build_model_b(_cfg("exp_resnet50_frozen.yaml"))
    pre = keras.Model(model.input, model.get_layer("imagenet_mean").output)
    gray = np.random.rand(2, 64, 64, 1).astype("float32")
    x = np.repeat(gray, 3, axis=-1)  # x-rays: R = G = B
    expected = keras.applications.resnet50.preprocess_input(x * 255.0)
    np.testing.assert_allclose(pre(x).numpy(), expected, atol=1e-3)


def test_saved_model_loads_without_custom_objects():
    cfg = _cfg("exp_resnet50_frozen.yaml")
    model = compile_model(build_model_b(cfg), cfg)
    x = np.random.rand(2, 64, 64, 3).astype("float32")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model_b.keras")
        model.save(path)
        loaded = keras.models.load_model(path, compile=False)
        np.testing.assert_allclose(model.predict(x, verbose=0), loaded.predict(x, verbose=0), atol=1e-5)


@pytest.mark.parametrize("builder", ["b", "c"])
def test_param_formulas_match_keras(builder):
    model = build_model_b(_cfg("exp_resnet50_frozen.yaml")) if builder == "b" else build_model_c(_cfg())
    table = param_table(model)
    totals = summarize(model, table)

    assert totals["all_layers_match"]
    assert totals["my_total"] == totals["keras_total"]
    assert totals["my_trainable"] == totals["keras_trainable"]


def test_gradient_tape_loss_goes_down():
    # small model so the test is fast; the real run on Model B is in src/gradient_tape_step.py
    from src.gradient_tape_step import run_steps

    tf.random.set_seed(0)
    model = keras.Sequential(
        [keras.Input((8,)), keras.layers.Dense(16, activation="relu"), keras.layers.Dense(1, activation="sigmoid")]
    )
    x = tf.random.uniform((16, 8), seed=1)
    y = tf.constant([0, 1] * 8, tf.float32)

    losses = run_steps(model, x, y, steps=20, lr=1e-2, verbose=False)
    assert losses[-1] < losses[0]


def test_gradient_tape_updates_only_trainable_weights():
    from src.gradient_tape_step import run_steps

    model = build_model_b(_cfg("exp_resnet50_frozen.yaml", size=32))
    base_before = [w.numpy().copy() for w in model.get_layer("resnet50").weights[:4]]
    head_before = model.get_layer("fc").kernel.numpy().copy()

    x = tf.random.uniform((4, 32, 32, 3), seed=2)
    run_steps(model, x, tf.constant([0, 1, 0, 1], tf.float32), steps=1, lr=1e-3, verbose=False)

    assert all(np.allclose(a, w.numpy()) for a, w in zip(base_before, model.get_layer("resnet50").weights[:4]))
    assert not np.allclose(head_before, model.get_layer("fc").kernel.numpy())
