"""Tests for the evaluation helpers and the single-image predict pipeline (Checkpoint 3)."""

from __future__ import annotations

import os
import tempfile

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluate import (
    evaluate_baselines,
    evaluate_model,
    per_class_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    save_summary_row,
    show_worst_predictions,
    worst_predictions,
)


def _make_images(folder, n):
    paths = []
    for i in range(n):
        p = os.path.join(folder, f"img{i}.png")
        Image.new("L", (40, 30), color=(i * 37) % 256).save(p)
        paths.append(p)
    return paths


def _fake_df(paths, labels):
    return pd.DataFrame(
        {
            "image_path": paths,
            "abs_path": paths,
            "body_part": ["XR_WRIST"] * len(paths),
            "study_id": [f"XR_WRIST/patient{i // 2}/study1" for i in range(len(paths))],
            "label": labels,
        }
    )


def test_per_class_metrics():
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0])
    m = per_class_metrics(y_true, y_pred)

    assert m["Normal"]["support"] == 3
    assert m["Abnormal"]["support"] == 2
    assert m["Normal"]["recall"] == pytest.approx(2 / 3)
    assert m["Abnormal"]["recall"] == pytest.approx(0.5)
    assert m["Abnormal"]["precision"] == pytest.approx(0.5)


def test_worst_predictions_order():
    df = _fake_df([f"x{i}.png" for i in range(6)], [1, 0, 1, 0, 1, 0])
    probs = np.array([0.9, 0.95, 0.05, 0.1, 0.6, 0.4])
    worst = worst_predictions(df, probs, k=3)

    assert len(worst) == 3
    # abnormal with p=0.05 and normal with p=0.95 are the two biggest mistakes
    assert set(worst["image_path"][:2]) == {"x1.png", "x2.png"}
    assert list(worst["error"]) == sorted(worst["error"], reverse=True)
    assert {"prob_abnormal", "pred", "error"} <= set(worst.columns)


def test_plots_are_saved():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.6, 0.4, 0.9, 0.1])
    y_pred = (y_prob >= 0.5).astype(int)

    with tempfile.TemporaryDirectory() as tmp:
        cm_path = os.path.join(tmp, "cm.png")
        roc_path = os.path.join(tmp, "roc.png")
        grid_path = os.path.join(tmp, "worst.png")

        plot_confusion_matrix(y_true, y_pred, save_path=cm_path)
        plot_roc_curve(y_true, y_prob, save_path=roc_path)

        paths = _make_images(tmp, 6)
        worst = worst_predictions(_fake_df(paths, list(y_true)), y_prob, k=6)
        show_worst_predictions(worst, cols=3, save_path=grid_path)

        for p in (cm_path, roc_path, grid_path):
            assert os.path.isfile(p) and os.path.getsize(p) > 0


def test_save_summary_row_replaces_same_model():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "val_results.csv")
        save_summary_row({"model": "model_a", "accuracy": 0.6, "kappa": 0.1}, csv_path)
        save_summary_row({"model": "model_b", "accuracy": 0.7, "kappa": 0.3}, csv_path)
        save_summary_row({"model": "model_a", "accuracy": 0.65, "kappa": 0.2}, csv_path)

        table = pd.read_csv(csv_path)
        assert sorted(table["model"]) == ["model_a", "model_b"]
        assert table.loc[table["model"] == "model_a", "accuracy"].item() == pytest.approx(0.65)


def _tiny_model(size, softmax=False):
    tf = pytest.importorskip("tensorflow")
    inputs = tf.keras.Input(shape=(size, size, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    if softmax:
        outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    else:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)


def test_evaluate_model_with_data_pipeline():
    pytest.importorskip("tensorflow")
    from src.data import load_config, make_tf_datasets

    cfg = load_config("configs/base.yaml")
    cfg["image"]["target_size"] = [32, 32]
    cfg["training"]["batch_size"] = 4
    cfg["augmentation"]["enabled"] = False

    with tempfile.TemporaryDirectory() as tmp:
        paths = _make_images(tmp, 10)
        df = _fake_df(paths, [0, 1] * 5)
        _, val_ds, _ = make_tf_datasets(df, df, df, cfg)

        out_dir = os.path.join(tmp, "eval")
        probs_path = os.path.join(out_dir, "val_probs.csv")
        results, worst = evaluate_model(
            _tiny_model(32), val_ds, df, name="tiny", out_dir=out_dir, show=False, probs_path=probs_path
        )

        assert results["n_images"] == 10
        assert 0.0 <= results["accuracy"] <= 1.0
        assert set(results["per_class"]) == {"Normal", "Abnormal"}
        assert np.array(results["confusion_matrix"]).sum() == 10
        assert len(worst) == 10
        for name in ("confusion_matrix.png", "roc_curve.png", "worst_predictions.png", "metrics.json"):
            assert os.path.isfile(os.path.join(out_dir, name))

        # one row per image, and the metrics can be computed again from the file
        probs = pd.read_csv(probs_path)
        assert list(probs["image_path"]) == list(df["image_path"])
        pred = (probs["prob_abnormal"] >= 0.5).astype(int)
        assert (pred == probs["label"]).mean() == pytest.approx(results["accuracy"])


def test_probs_are_saved_even_if_a_plot_fails(tmp_path, monkeypatch):
    class Half:
        def predict(self, ds, verbose=0):
            return np.full((4, 1), 0.5)

    def broken(*args, **kwargs):
        raise RuntimeError("plot failed")

    monkeypatch.setattr("src.evaluate.plot_confusion_matrix", broken)
    df = _fake_df([f"x{i}.png" for i in range(4)], [0, 1, 0, 1])
    probs_path = tmp_path / "run" / "test_probs.csv"
    with pytest.raises(RuntimeError):
        evaluate_model(Half(), None, df, show=False, probs_path=str(probs_path))
    assert len(pd.read_csv(probs_path)) == 4


def test_evaluate_baselines_on_test_split(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    paths = _make_images(str(images), 20)
    df = _fake_df(paths, [0, 0, 0, 1] * 5)
    monkeypatch.chdir(tmp_path)

    results = evaluate_baselines(df.iloc[:12], df.iloc[12:], "test")

    table = pd.read_csv("experiments/eval_test/test_results.csv").set_index("model")
    assert list(table.index) == ["MajorityBaseline", "LogisticBaseline_unweighted", "LogisticBaseline_balanced"]
    assert (table["n_images"] == 8).all()
    assert table.loc["MajorityBaseline", "accuracy"] == pytest.approx(0.75)
    assert table.loc["MajorityBaseline", "recall"] == 0
    assert len(results) == 3
    assert len(pd.read_csv("experiments/eval_test/LogisticBaseline_balanced/test_probs.csv")) == 8
    assert not os.path.exists("experiments/eval")


@pytest.mark.parametrize("softmax", [False, True])
def test_predict_single(softmax):
    pytest.importorskip("tensorflow")
    from src.predict import predict_single

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "tiny.keras")
        _tiny_model(224, softmax=softmax).save(model_path)
        image_path = _make_images(tmp, 1)[0]

        result = predict_single(image_path, model_path=model_path, config_path="configs/base.yaml")

        assert result["label"] in (0, 1)
        assert result["class_name"] in ("Normal", "Abnormal")
        assert 0.5 <= result["confidence"] <= 1.0
        assert 0.0 <= result["prob_abnormal"] <= 1.0


def test_predict_single_missing_image():
    pytest.importorskip("tensorflow")
    from src.predict import predict_single

    with pytest.raises(FileNotFoundError):
        predict_single("does/not/exist.png", model_path="models/none.keras")
