"""
measure_inference.py — Inference time per image (ms) and model size on disk (MB).

Times the full predict_single() call (read image, preprocess, predict), which is
what the demo app runs. The first calls are skipped because they include loading
the model and building the graph.

Usage:
    python -m src.measure_inference --model models/final_model.keras --image path/to/xray.png

Authors: Team — Evaluation & Deployment Engineer work package.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from src.predict import predict_single


def measure(model_path: str, image_path: str, runs: int = 50, warmup: int = 5,
            config_path: str = "configs/base.yaml") -> dict:
    """Return the model size and the time of `runs` single-image predictions."""
    for _ in range(warmup):
        predict_single(image_path, model_path, config_path)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        predict_single(image_path, model_path, config_path)
        times.append((time.perf_counter() - start) * 1000)

    return {
        "model": os.path.basename(model_path),
        "size_mb": round(os.path.getsize(model_path) / 1024**2, 2),
        "runs": runs,
        "mean_ms": round(float(np.mean(times)), 2),
        "median_ms": round(float(np.median(times)), 2),
        "std_ms": round(float(np.std(times)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure inference time and model size")
    parser.add_argument("--model", type=str, default="models/final_model.keras")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--out", type=str, default="experiments/inference.json")
    args = parser.parse_args()

    import tensorflow as tf

    result = measure(args.model, args.image, runs=args.runs, config_path=args.config)
    result["device"] = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
