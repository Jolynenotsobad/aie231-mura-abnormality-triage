"""Tests for threshold tuning, inference timing and the demo app (Checkpoint 4)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.measure_inference import measure
from src.tune_threshold import THRESHOLDS, build_table, main, pick_threshold


def _val_frame(n=200):
    rng = np.random.default_rng(0)
    label = np.repeat(rng.integers(0, 2, n // 2), 2)  # two images per study
    prob = np.clip(0.3 + 0.25 * label + rng.normal(0, 0.15, n), 0, 1)
    return pd.DataFrame({
        "image_path": [f"img{i}.png" for i in range(n)],
        "study_id": [f"study{i // 2}" for i in range(n)],
        "body_part": "XR_WRIST",
        "label": label,
        "prob_abnormal": prob,
    })


def test_table_recall_goes_down_with_threshold():
    df = _val_frame()
    table = build_table(df, df["prob_abnormal"].values)
    assert list(table["threshold"]) == list(THRESHOLDS)
    assert table["recall"].is_monotonic_decreasing
    assert table["study_recall"].is_monotonic_decreasing


def test_pick_threshold_respects_kappa_drop():
    table = pd.DataFrame({
        "threshold": [0.3, 0.4, 0.5],
        "recall": [0.9, 0.8, 0.6],
        "kappa": [0.40, 0.51, 0.52],
    })
    assert pick_threshold(table, max_kappa_drop=0.02) == 0.4
    assert pick_threshold(table, max_kappa_drop=0.0) == 0.5
    assert pick_threshold(table, max_kappa_drop=0.2) == 0.3


def test_main_from_saved_probs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _val_frame().to_csv("probs.csv", index=False)
    monkeypatch.setattr("sys.argv", ["tune_threshold", "--probs", "probs.csv", "--name", "m"])
    main()
    out = tmp_path / "experiments" / "eval" / "m"
    assert (out / "threshold_sweep.csv").is_file()
    assert (out / "threshold_sweep.png").is_file()


@pytest.fixture
def tiny_model(tmp_path):
    tf = pytest.importorskip("tensorflow")
    model = tf.keras.Sequential([
        tf.keras.layers.Input((224, 224, 3)),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model_path = str(tmp_path / "tiny.keras")
    model.save(model_path)
    image_path = str(tmp_path / "xray.png")
    Image.new("L", (60, 80), color=120).save(image_path)
    return model_path, image_path


def test_measure(tiny_model):
    result = measure(*tiny_model, runs=3, warmup=1)
    assert result["mean_ms"] > 0
    assert result["size_mb"] > 0


def test_app_predict(tiny_model):
    gr = pytest.importorskip("gradio")
    from app.app import build_app, make_predict_fn

    model_path, image_path = tiny_model
    predict = make_predict_fn(model_path, "configs/base.yaml")
    text, probs = predict(image_path, 0.05)
    assert "Abnormal" in text
    assert sum(probs.values()) == pytest.approx(1.0)
    with pytest.raises(gr.Error):
        predict(None, 0.5)
    assert build_app(model_path) is not None
