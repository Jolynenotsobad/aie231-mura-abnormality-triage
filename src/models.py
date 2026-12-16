"""
models.py — Baseline models and neural network interfaces for MURA triage.

Checkpoint 2 delivers the two mandatory benchmark baselines before any deep
neural network:
  1. ``MajorityBaseline`` — trivial majority-class predictor (predicts Normal = 0).
  2. ``LogisticBaseline`` — leak-free ``StandardScaler`` + L2-regularized
     logistic regression trained on flattened 64x64 grayscale pixels, evaluated
     both unweighted and with ``class_weight='balanced'`` to quantify the
     effect of imbalance handling on per-class recall.

Checkpoint 3 adds the neural network architectures:
  - ``CustomCNN`` / ``build_model_a`` — Model A: 4-block custom CNN from scratch.
  - ``build_model_b`` — ResNet-50 pretrained on ImageNet, base frozen, new classifier.
  - ``build_model_c`` — same network with the last ResNet stage (conv5) unfrozen,
    trained with a small learning rate.

Authors: Team — Baseline & Analysis Engineer + Model Architect work packages.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import compute_metrics


# ════════════════════════════════════════════════════════════
#  BASELINES  (Checkpoint 2)
# ════════════════════════════════════════════════════════════


class MajorityBaseline:
    """Trivial baseline: always predicts the training majority class (Normal = 0).

    Establishes the chance-level performance floor (kappa = 0, abnormal recall = 0)
    and illustrates why raw accuracy (~59.9% on validation) is misleading on
    imbalanced musculoskeletal screening data.
    """

    def __init__(self) -> None:
        self.clf = DummyClassifier(strategy="most_frequent")
        self.name = "MajorityBaseline"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MajorityBaseline":
        """Fit the trivial baseline on training labels."""
        self.clf.fit(self._flatten(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the majority class for every input sample."""
        return self.clf.predict(self._flatten(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates."""
        return self.clf.predict_proba(self._flatten(X))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Compute triage metrics on an evaluation split."""
        X_flat = self._flatten(X)
        preds = self.clf.predict(X_flat)
        probs = self.clf.predict_proba(X_flat)[:, 1]
        metrics = compute_metrics(y, preds, y_prob=probs)
        metrics["model"] = self.name
        return metrics

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        return X.reshape(X.shape[0], -1) if X.ndim > 2 else X


class LogisticBaseline:
    """Simple learned baseline: StandardScaler + Logistic Regression on 64x64 pixels.

    Uses a scikit-learn ``Pipeline`` so pixel standardization is fitted strictly
    on the training split and applied unchanged to validation/test (no leakage).

    Parameters
    ----------
    C : float
        Inverse L2 regularization strength (default 0.01 for 4,096 correlated pixels).
    max_iter : int
        Maximum L-BFGS iterations.
    class_weight : str or dict or None
        Passed to ``LogisticRegression``; set to ``"balanced"`` to handle
        class imbalance or ``None`` for the unweighted comparison.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        C: float = 0.01,
        max_iter: int = 1000,
        class_weight: Optional[str] = "balanced",
        seed: int = 42,
    ) -> None:
        self.class_weight = class_weight
        suffix = "balanced" if class_weight == "balanced" else "unweighted"
        self.name = f"LogisticBaseline_{suffix}"
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        max_iter=max_iter,
                        solver="lbfgs",
                        class_weight=class_weight,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticBaseline":
        """Fit scaler + logistic regression strictly on training features."""
        self.pipeline.fit(self._flatten(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels (0 = normal, 1 = abnormal)."""
        return self.pipeline.predict(self._flatten(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities ``[P(normal), P(abnormal)]``."""
        return self.pipeline.predict_proba(self._flatten(X))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Compute triage metrics on an evaluation split."""
        X_flat = self._flatten(X)
        preds = self.pipeline.predict(X_flat)
        probs = self.pipeline.predict_proba(X_flat)[:, 1]
        metrics = compute_metrics(y, preds, y_prob=probs)
        metrics["model"] = self.name
        return metrics

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        return X.reshape(X.shape[0], -1) if X.ndim > 2 else X


# ------------------------------------------------------------
#  Model A (Checkpoint 3): Custom CNN built from scratch
# ------------------------------------------------------------


class CustomCNN:
    """Model A: Custom 4-block Convolutional Neural Network built from scratch."""

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (224, 224, 3),
        filters: tuple[int, ...] = (32, 64, 128, 256),
        dense_units: int = 64,
        dropout_rate: float = 0.3,
        activation: str = "relu",
        seed: int = 42,
    ) -> None:
        self.input_shape = input_shape
        self.filters = tuple(int(f) for f in filters)
        self.dense_units = int(dense_units)
        self.dropout_rate = float(dropout_rate)
        self.activation = str(activation).strip().lower()
        self.seed = int(seed)
        self.name = "ModelA_CustomCNN"
        self.model = self._build()

    def _build(self):
        import tensorflow as tf
        from tensorflow.keras import layers, models

        tf.keras.utils.set_random_seed(self.seed)
        inputs = layers.Input(shape=self.input_shape, name="input_image")
        x = inputs

        for idx, num_filters in enumerate(self.filters, start=1):
            x = layers.Conv2D(
                num_filters,
                kernel_size=(3, 3),
                padding="same",
                use_bias=False,
                name=f"conv_block{idx}",
            )(x)
            x = layers.BatchNormalization(name=f"bn_block{idx}")(x)
            x = layers.Activation(
                self.activation, name=f"{self.activation}_block{idx}"
            )(x)
            if idx < len(self.filters):
                x = layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_block{idx}")(x)
            else:
                x = layers.GlobalAveragePooling2D(name="gap")(x)

        x = layers.Dropout(self.dropout_rate, name="drop_head")(x)
        x = layers.Dense(self.dense_units, activation=self.activation, name="fc_hidden")(x)
        x = layers.Dropout(self.dropout_rate * 0.5, name="drop_fc")(x)
        outputs = layers.Dense(1, activation="sigmoid", name="abnormal_prob")(x)

        return models.Model(inputs=inputs, outputs=outputs, name=self.name)

    def get_model(self):
        return self.model


def build_model_a(
    input_shape: Optional[tuple[int, int, int]] = None,
    filters: Optional[tuple[int, ...]] = None,
    dense_units: Optional[int] = None,
    dropout_rate: Optional[float] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    cfg: Optional[dict] = None,
):
    """Factory helper returning Model A (custom CNN from scratch).

    Total parameters at (224, 224, 3): 406,369 (405,409 trainable, 960 non-trainable).
    """
    model_cfg = cfg.get("model", {}) if cfg is not None else {}

    if input_shape is None:
        if cfg is not None and "image" in cfg:
            img_h, img_w = cfg["image"]["target_size"]
            input_shape = (int(img_h), int(img_w), 3)
        else:
            input_shape = (224, 224, 3)

    if filters is None:
        cfg_filters = model_cfg.get("filters")
        filters = tuple(int(f) for f in cfg_filters) if cfg_filters is not None else (32, 64, 128, 256)
    if dense_units is None:
        dense_units = int(model_cfg.get("dense_units", 64))
    if dropout_rate is None:
        dropout_rate = float(model_cfg.get("dropout_rate", 0.3))
    if activation is None:
        activation = str(model_cfg.get("activation", "relu"))
    if seed is None:
        seed = int(cfg.get("seed", 42)) if cfg is not None else 42

    return CustomCNN(
        input_shape=input_shape,
        filters=filters,
        dense_units=dense_units,
        dropout_rate=dropout_rate,
        activation=activation,
        seed=seed,
    ).get_model()


# ------------------------------------------------------------
#  Models B and C (Checkpoint 3): ResNet-50 transfer learning
# ------------------------------------------------------------

# ImageNet means used by keras resnet50.preprocess_input (BGR order, 0-255 scale)
IMAGENET_BGR_MEAN = [103.939, 116.779, 123.68]


def resnet_preprocessing(inputs):
    """Turn the 0-1 images from data.py into what the pretrained ResNet-50 expects.

    resnet50.preprocess_input wants 0-255 pixels in BGR order with the ImageNet
    mean subtracted. X-rays are grayscale (R = G = B after decode_png(channels=3)),
    so the RGB->BGR flip changes nothing and x * 255 - mean is exactly the same.
    Built-in layers are used instead of a Lambda so the saved .keras model loads
    without custom code (predict.py).
    """
    from tensorflow import keras

    x = keras.layers.Rescaling(255.0, name="to_0_255")(inputs)
    x = keras.layers.Normalization(
        mean=IMAGENET_BGR_MEAN, variance=[1.0, 1.0, 1.0], name="imagenet_mean"
    )(x)
    return x


def _resnet50_classifier(cfg: dict, name: str):
    from tensorflow import keras

    img_h, img_w = cfg["image"]["target_size"]
    model_cfg = cfg.get("model", {})
    units = int(model_cfg.get("dense_units", 256))
    # the configs use "dropout_rate" (same key as train.py)
    dropout = float(model_cfg.get("dropout_rate", model_cfg.get("dropout", 0.5)))
    activation = str(model_cfg.get("activation", "relu")).strip().lower()
    weights = model_cfg.get("weights", "imagenet")

    inputs = keras.Input(shape=(img_h, img_w, 3), name="image")
    x = resnet_preprocessing(inputs)

    base = keras.applications.ResNet50(
        include_top=False, weights=weights, input_shape=(img_h, img_w, 3)
    )
    base.trainable = False
    # training=False keeps batch norm in inference mode, also when model C unfreezes conv5
    x = base(x, training=False)

    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dense(units, activation=activation, name="fc")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="abnormal_prob")(x)
    return keras.Model(inputs, outputs, name=name)


def build_model_b(cfg: dict):
    """Model B: ResNet-50 (ImageNet weights) with a frozen base and a new classifier.

    Only the head is trained: GAP -> Dense(256, relu) -> Dropout(0.5) -> Dense(1, sigmoid).
    """
    return _resnet50_classifier(cfg, name="model_b_resnet50_frozen")


def build_model_c(cfg: dict, weights_from=None):
    """Model C: same network as Model B with the last ResNet stage (conv5) unfrozen.

    ``weights_from`` can be a trained Model B (model or .keras path). Its weights are
    copied first so C fine-tunes on top of a classifier that already works, which is
    the usual way to fine-tune (a random head would send big gradients into conv5).
    With train.py the same can be done from the config: ``model: init_from: models/model_b.keras``.
    Batch norm layers stay frozen.
    """
    from tensorflow import keras

    model = _resnet50_classifier(cfg, name="model_c_resnet50_finetune")

    if weights_from is None:
        weights_from = cfg.get("model", {}).get("init_from")
    if weights_from is not None:
        if isinstance(weights_from, (str, os.PathLike)):
            weights_from = keras.models.load_model(weights_from, compile=False)
        model.set_weights(weights_from.get_weights())

    # config gives the first layer to unfreeze, e.g. conv5_block1_1_conv -> the whole conv5 stage
    unfreeze_from = cfg.get("model", {}).get("unfreeze_from", "conv5_block1_1_conv")
    stage = unfreeze_from.split("_block")[0]

    base = model.get_layer("resnet50")
    base.trainable = True
    for layer in base.layers:
        is_bn = isinstance(layer, keras.layers.BatchNormalization)
        layer.trainable = layer.name.startswith(stage) and not is_bn
    return model


def compile_model(model, cfg: dict):
    """Compile with the optimizer and learning rate from the config and binary cross-entropy."""
    from tensorflow import keras

    train_cfg = cfg["training"]
    lr = float(train_cfg["learning_rate"])
    if str(train_cfg.get("optimizer", "adam")).lower() == "sgd":
        optimizer = keras.optimizers.SGD(learning_rate=lr, momentum=float(train_cfg.get("momentum", 0.0)))
    else:
        optimizer = keras.optimizers.Adam(learning_rate=lr)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model
