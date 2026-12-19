"""
predict.py — Inference pipeline for MURA abnormality detection.

Takes one X-ray image, applies the same preprocessing as training
(3 channels, resize to the config size, scale pixels to 0-1), runs a saved
Keras model and returns the prediction with its confidence.

Usage:
    python -m src.predict --image path/to/xray.png --model models/model_b.keras

Authors: Team — Evaluation & Deployment Engineer work package.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from src.data import load_config

CLASS_NAMES = ["Normal", "Abnormal"]
DEFAULT_SIZE = (224, 224)
DEFAULT_RESCALE = 1.0 / 255.0

# keep loaded models so calling predict_single many times (e.g. from the app) is fast
_models = {}


class _TFLiteModel:
    """Thin wrapper giving a TFLite interpreter the same .predict() API as Keras."""

    def __init__(self, model_path: str, num_threads: int = 4) -> None:
        import tensorflow as tf

        self._interpreter = tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)
        self._interpreter.allocate_tensors()
        self._in_det = self._interpreter.get_input_details()[0]
        self._out_det = self._interpreter.get_output_details()[0]

    def predict(self, x, verbose: int = 0) -> np.ndarray:
        arr = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
        arr = arr.astype(self._in_det["dtype"], copy=False)
        self._interpreter.set_tensor(self._in_det["index"], arr)
        self._interpreter.invoke()
        return np.asarray(self._interpreter.get_tensor(self._out_det["index"]))


def load_model(model_path: str):
    """Load a saved .keras or .tflite model once and reuse it."""
    import tensorflow as tf

    if model_path not in _models:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"model not found: {model_path}")
        if model_path.lower().endswith(".tflite"):
            _models[model_path] = _TFLiteModel(model_path)
        else:
            _models[model_path] = tf.keras.models.load_model(model_path, compile=False)
    return _models[model_path]


def preprocess_image(image_path: str, target_size=DEFAULT_SIZE, rescale: float = DEFAULT_RESCALE):
    """Read one image and prepare it exactly like data.make_tf_datasets does.

    Returns a batch of one image with shape (1, H, W, 3).
    """
    import tensorflow as tf

    raw = tf.io.read_file(image_path)
    # decode_image works for png and jpg, channels=3 turns grayscale x-rays into rgb
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, list(target_size))
    img = tf.cast(img, tf.float32) * rescale
    return tf.expand_dims(img, axis=0)


def _image_settings(config_path: str):
    if config_path and os.path.isfile(config_path):
        image_cfg = load_config(config_path).get("image", {})
        size = tuple(image_cfg.get("target_size", DEFAULT_SIZE))
        rescale = float(image_cfg.get("rescale", DEFAULT_RESCALE))
        return size, rescale
    return DEFAULT_SIZE, DEFAULT_RESCALE


def predict_single(
    image_path: str,
    model_path: str = "models/final_model.keras",
    config_path: str = "configs/base.yaml",
    threshold: float = 0.5,
) -> dict:
    """Run inference on a single X-ray image.

    Parameters
    ----------
    image_path : str
        Path to a PNG/JPEG X-ray image.
    model_path : str
        Path to the saved Keras model.
    config_path : str
        Config to read the image size and rescale from (same as training).
    threshold : float
        P(abnormal) at or above this is predicted Abnormal.

    Returns
    -------
    dict  with keys: label, class_name, confidence, prob_abnormal
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")

    size, rescale = _image_settings(config_path)
    model = load_model(model_path)
    x = preprocess_image(image_path, target_size=size, rescale=rescale)

    out = np.asarray(model.predict(x, verbose=0))
    if out.shape[-1] == 2:  # softmax with two outputs
        prob_abnormal = float(out[0, 1])
    else:  # single sigmoid output
        prob_abnormal = float(out.reshape(-1)[0])

    label = int(prob_abnormal >= threshold)
    confidence = prob_abnormal if label == 1 else 1.0 - prob_abnormal

    return {
        "label": label,
        "class_name": CLASS_NAMES[label],
        "confidence": confidence,
        "prob_abnormal": prob_abnormal,
    }


def main():
    parser = argparse.ArgumentParser(description="MURA single-image inference")
    parser.add_argument("--image", type=str, required=True, help="Path to X-ray image")
    parser.add_argument("--model", type=str, default="models/final_model.keras")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    result = predict_single(args.image, args.model, args.config, args.threshold)
    print(f"Prediction    : {result['class_name']}")
    print(f"Confidence    : {result['confidence']:.4f}")
    print(f"P(abnormal)   : {result['prob_abnormal']:.4f}")


if __name__ == "__main__":
    main()
