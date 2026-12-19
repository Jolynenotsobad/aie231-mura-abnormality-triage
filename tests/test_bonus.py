"""Unit tests for Bonus modules: model optimization (.tflite) and external evaluation."""

from __future__ import annotations

import os
import tempfile

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.external_eval import (
    compute_hardware_confounding,
    load_fracatlas_dataframe,
    plot_external_generalization,
)
from src.optimize_model import (
    export_inference_keras,
    export_tflite_variant,
    get_file_size_mb,
    plot_optimization_benchmark,
)


def _make_dummy_image(path: str, color: int = 128) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (64, 64), color=(color, color, color)).save(path)


def _tiny_binary_model():
    tf = pytest.importorskip("tensorflow")
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Conv2D(4, 3, activation="relu")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model


def test_export_infer_keras_and_tflite_and_predict():
    pytest.importorskip("tensorflow")
    from src.predict import predict_single

    model = _tiny_binary_model()
    with tempfile.TemporaryDirectory() as tmp:
        infer_path = export_inference_keras(model, os.path.join(tmp, "infer.keras"))
        fp16_path = export_tflite_variant(model, os.path.join(tmp, "model_fp16.tflite"), mode="fp16")
        int8_path = export_tflite_variant(model, os.path.join(tmp, "model_int8.tflite"), mode="int8")

        assert get_file_size_mb(infer_path) > 0
        assert get_file_size_mb(fp16_path) > 0
        assert get_file_size_mb(int8_path) > 0

        img_path = os.path.join(tmp, "sample.png")
        _make_dummy_image(img_path)

        res_keras = predict_single(img_path, model_path=infer_path, threshold=0.45)
        res_fp16 = predict_single(img_path, model_path=fp16_path, threshold=0.45)
        res_int8 = predict_single(img_path, model_path=int8_path, threshold=0.45)

        assert res_keras["prob_abnormal"] == pytest.approx(res_fp16["prob_abnormal"], abs=1e-2)
        assert 0.0 <= res_int8["prob_abnormal"] <= 1.0
        assert res_fp16["class_name"] in ("Normal", "Abnormal")


def test_export_tflite_invalid_mode():
    pytest.importorskip("tensorflow")
    model = _tiny_binary_model()
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="Unsupported TFLite"):
            export_tflite_variant(model, os.path.join(tmp, "bad.tflite"), mode="fp4")


def test_plot_optimization_benchmark():
    df = pd.DataFrame(
        [
            {"label": "Keras Original", "size_mb": 210.7, "size_reduction_x": 1.0, "cpu_median_ms": 120.0, "cpu_speedup_x": 1.0, "kappa": 0.54, "auc": 0.84},
            {"label": "TFLite FP16", "size_mb": 46.0, "size_reduction_x": 4.6, "cpu_median_ms": 60.0, "cpu_speedup_x": 2.0, "kappa": 0.54, "auc": 0.84},
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = plot_optimization_benchmark(df, out_path=os.path.join(tmp, "opt.png"))
        assert os.path.isfile(out) and os.path.getsize(out) > 0


def test_load_fracatlas_and_hardware_confounding():
    with tempfile.TemporaryDirectory() as tmp:
        _make_dummy_image(os.path.join(tmp, "images", "Fractured", "IMG1.jpg"), 200)
        _make_dummy_image(os.path.join(tmp, "images", "Non_fractured", "IMG2.jpg"), 100)
        _make_dummy_image(os.path.join(tmp, "images", "Non_fractured", "IMG3.jpg"), 150)

        pd.DataFrame(
            [
                {"image_id": "IMG1.jpg", "hand": 1, "leg": 0, "hip": 0, "shoulder": 0, "hardware": 0, "fractured": 1},
                {"image_id": "IMG2.jpg", "hand": 1, "leg": 0, "hip": 0, "shoulder": 0, "hardware": 0, "fractured": 0},
                {"image_id": "IMG3.jpg", "hand": 0, "leg": 1, "hip": 0, "shoulder": 0, "hardware": 1, "fractured": 0},
                {"image_id": "MISSING.jpg", "hand": 1, "leg": 0, "hip": 0, "shoulder": 0, "hardware": 0, "fractured": 0},
            ]
        ).to_csv(os.path.join(tmp, "dataset.csv"), index=False)

        df = load_fracatlas_dataframe(tmp)
        assert len(df) == 3
        assert list(df["upper_limb"]) == [1, 1, 0]
        assert list(df["lower_limb"]) == [0, 0, 1]

        probs = np.array([0.85, 0.20, 0.90])
        hw = compute_hardware_confounding(df, probs, threshold=0.45)
        assert hw["non_fractured_no_hardware"]["n"] == 1
        assert hw["non_fractured_no_hardware"]["fpr"] == pytest.approx(0.0)
        assert hw["non_fractured_with_hardware"]["n"] == 1
        assert hw["non_fractured_with_hardware"]["fpr"] == pytest.approx(1.0)

        summary = pd.DataFrame(
            [
                {"dataset": "MURA Test", "auc": 0.83, "recall": 0.67, "kappa": 0.54},
                {"dataset": "FracAtlas", "auc": 0.63, "recall": 0.40, "kappa": 0.13},
            ]
        )
        by_region = {
            "leg": {"n_images": 100, "auc": 0.71, "recall": 0.44, "normal_recall": 0.84},
            "hand": {"n_images": 80, "auc": 0.56, "recall": 0.35, "normal_recall": 0.74},
        }
        out = plot_external_generalization(summary, by_region, out_path=os.path.join(tmp, "ext.png"))
        assert os.path.isfile(out) and os.path.getsize(out) > 0
