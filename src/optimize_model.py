"""
optimize_model.py — Model-size and inference-speed optimization benchmark (Bonus).

Exports the frozen Keras model (``models/final_model.keras``) into compact
deployment formats and measures disk size, CPU/GPU single-image latency, and
validation-split metric preservation (keeping the internal test split strictly
one-shot):

  1. ``keras_original`` : saved ``final_model.keras`` (with optimizer state)
  2. ``keras_infer``    : inference-only ``.keras`` (``include_optimizer=False``)
  3. ``tflite_fp32``    : TFLite float32 flatbuffer
  4. ``tflite_fp16``    : TFLite float16 weight quantization
  5. ``tflite_int8``    : TFLite dynamic-range INT8 weight quantization

Usage:
    python -m src.optimize_model \
        --config configs/exp_final.yaml \
        --model models/final_model.keras \
        --data-root ~/MURA-v1.1 \
        --threshold 0.45 \
        --runs 50
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import compute_metrics


def get_file_size_mb(path: str) -> float:
    """Return file size in megabytes (MiB, 1024^2 bytes)."""
    return os.path.getsize(path) / (1024.0 * 1024.0)


def export_inference_keras(model, out_path: str) -> str:
    """Save a Keras model without optimizer state for lean deployment."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    model.save(out_path, include_optimizer=False)
    return out_path


def export_tflite_variant(model, out_path: str, mode: str = "fp32") -> str:
    """Convert a Keras model to a TFLite flatbuffer (fp32, fp16, or int8 dynamic)."""
    import tensorflow as tf

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if mode == "fp32":
        pass
    elif mode == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    else:
        raise ValueError(f"Unsupported TFLite export mode: {mode!r}")

    tflite_bytes = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_bytes)
    return out_path


def predict_tflite_probs(
    tflite_path: str,
    ds,
    num_threads: Optional[int] = None,
) -> np.ndarray:
    """Run batched inference over a tf.data.Dataset using a TFLite interpreter."""
    import tensorflow as tf

    threads = num_threads or max(1, min(8, os.cpu_count() or 4))
    interpreter = tf.lite.Interpreter(model_path=tflite_path, num_threads=threads)
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    probs: List[np.ndarray] = []
    allocated_bs: Optional[int] = None

    for x_batch, _ in ds:
        x_np = x_batch.numpy().astype(in_det["dtype"], copy=False)
        bs = x_np.shape[0]
        if bs != allocated_bs:
            interpreter.resize_tensor_input(in_det["index"], list(x_np.shape))
            interpreter.allocate_tensors()
            in_det = interpreter.get_input_details()[0]
            out_det = interpreter.get_output_details()[0]
            allocated_bs = bs

        interpreter.set_tensor(in_det["index"], x_np)
        interpreter.invoke()
        out = interpreter.get_tensor(out_det["index"])
        if out.ndim == 2 and out.shape[-1] == 2:
            probs.append(out[:, 1].astype(np.float64))
        else:
            probs.append(out.reshape(-1).astype(np.float64))

    return np.concatenate(probs, axis=0)


def measure_keras_latency_ms(
    model,
    image_path: str,
    target_size: Tuple[int, int] = (224, 224),
    rescale: float = 1.0 / 255.0,
    n_runs: int = 50,
    warmup: int = 5,
    device: str = "/CPU:0",
) -> Dict[str, float]:
    """Measure end-to-end single-image latency (preprocess + forward) on a given TF device."""
    import tensorflow as tf
    from src.predict import preprocess_image

    @tf.function(reduce_retracing=True)
    def _infer(x):
        return model(x, training=False)

    def _step():
        x = preprocess_image(image_path, target_size=target_size, rescale=rescale)
        _ = _infer(x).numpy()

    with tf.device(device):
        for _ in range(warmup):
            _step()
        times_ms: List[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _step()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def measure_tflite_latency_ms(
    tflite_path: str,
    image_path: str,
    target_size: Tuple[int, int] = (224, 224),
    rescale: float = 1.0 / 255.0,
    n_runs: int = 50,
    warmup: int = 5,
    num_threads: Optional[int] = None,
) -> Dict[str, float]:
    """Measure end-to-end single-image CPU latency (preprocess + TFLite invoke)."""
    import tensorflow as tf
    from src.predict import preprocess_image

    threads = num_threads or max(1, min(8, os.cpu_count() or 4))
    interpreter = tf.lite.Interpreter(model_path=tflite_path, num_threads=threads)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    def _step():
        x = preprocess_image(image_path, target_size=target_size, rescale=rescale).numpy()
        interpreter.set_tensor(in_det["index"], x.astype(in_det["dtype"], copy=False))
        interpreter.invoke()
        _ = interpreter.get_tensor(out_det["index"])

    for _ in range(warmup):
        _step()

    times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _step()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def plot_optimization_benchmark(
    df: pd.DataFrame,
    out_path: str = "experiments/optimization_benchmark.png",
) -> str:
    """Plot a 3-panel summary comparing model size, CPU latency, and validation kappa/AUC."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    labels = df["label"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    colors = ["#4c72b0", "#55a868", "#8172b2", "#dd8452", "#c44e52"][: len(labels)]

    # Panel 1: Disk size (MB)
    bars1 = axes[0].bar(x, df["size_mb"], color=colors, width=0.6)
    axes[0].set_title("Model Size on Disk (MB)")
    axes[0].set_ylabel("Size (MB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, ratio in zip(bars1, df["size_reduction_x"]):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(df["size_mb"]) * 0.02,
            f"{h:.1f} MB\n({ratio:.1f}x)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    axes[0].set_ylim(0, max(df["size_mb"]) * 1.22)

    # Panel 2: Native single-image inference latency (Keras on GPU if available, TFLite on CPU)
    lat_col = "native_median_ms" if "native_median_ms" in df.columns else "cpu_median_ms"
    spd_col = "native_speedup_x" if "native_speedup_x" in df.columns else "cpu_speedup_x"
    lat_title = (
        "Single-Image Latency (Keras GPU vs TFLite CPU)"
        if "native_median_ms" in df.columns
        else "CPU Inference Latency (Median ms)"
    )
    bars2 = axes[1].bar(x, df[lat_col], color=colors, width=0.6)
    axes[1].set_title(lat_title)
    axes[1].set_ylabel("Median Latency (ms / image)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, spd in zip(bars2, df[spd_col]):
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(df[lat_col]) * 0.02,
            f"{h:.1f} ms\n({spd:.1f}x)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    axes[1].set_ylim(0, max(df[lat_col]) * 1.24)

    # Panel 3: Validation metric retention (Kappa & ROC-AUC)
    width = 0.35
    b_k = axes[2].bar(x - width / 2, df["kappa"], width=width, label="Cohen's Kappa", color="#2b5c8f")
    b_a = axes[2].bar(x + width / 2, df["auc"], width=width, label="ROC-AUC", color="#e07b39")
    axes[2].set_title("Metric Retention (Val, thr=0.45)")
    axes[2].set_ylabel("Score")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8.5)
    for bar in b_k:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)
    for bar in b_a:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_benchmark(
    config_path: str,
    model_path: str,
    out_dir: str = "models/optimized",
    data_root: Optional[str] = None,
    threshold: float = 0.45,
    n_runs: int = 50,
    csv_out: str = "experiments/optimization_benchmark.csv",
    json_out: str = "experiments/optimization_benchmark.json",
    plot_out: str = "experiments/optimization_benchmark.png",
) -> pd.DataFrame:
    """Export optimized model variants and measure size, latency, and validation metrics."""
    import tensorflow as tf
    from src.data import load_config, prepare_data

    cfg = load_config(config_path)
    data = prepare_data(cfg=cfg, data_root=data_root, build_tf=True)
    val_ds, val_df = data["val_ds"], data["val_df"]
    y_true = val_df["label"].values
    path_col = "abs_path" if "abs_path" in val_df.columns else "image_path"
    sample_image = str(val_df[path_col].iloc[0])

    img_cfg = cfg.get("image", {})
    target_size = tuple(img_cfg.get("target_size", (224, 224)))
    rescale = float(img_cfg.get("rescale", 1.0 / 255.0))

    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading baseline model: {model_path}", flush=True)
    model = tf.keras.models.load_model(model_path, compile=False)

    # Export optimized artifacts
    infer_keras_path = os.path.join(out_dir, "final_model_infer.keras")
    fp32_path = os.path.join(out_dir, "final_model_fp32.tflite")
    fp16_path = os.path.join(out_dir, "final_model_fp16.tflite")
    int8_path = os.path.join(out_dir, "final_model_int8.tflite")

    if not os.path.isfile(infer_keras_path):
        print("Exporting inference-only Keras model...", flush=True)
        export_inference_keras(model, infer_keras_path)
    if not os.path.isfile(fp32_path):
        print("Exporting TFLite FP32...", flush=True)
        export_tflite_variant(model, fp32_path, mode="fp32")
    if not os.path.isfile(fp16_path):
        print("Exporting TFLite FP16...", flush=True)
        export_tflite_variant(model, fp16_path, mode="fp16")
    if not os.path.isfile(int8_path):
        print("Exporting TFLite INT8 (dynamic range)...", flush=True)
        export_tflite_variant(model, int8_path, mode="int8")

    has_gpu = bool(tf.config.list_physical_devices("GPU"))

    # Baseline predictions on validation split
    print("Evaluating Keras baseline on validation split...")
    base_probs = model.predict(val_ds, verbose=0).reshape(-1).astype(np.float64)

    infer_model = tf.keras.models.load_model(infer_keras_path, compile=False)
    infer_probs = infer_model.predict(val_ds, verbose=0).reshape(-1).astype(np.float64)

    print("Evaluating TFLite FP32 on validation split...")
    fp32_probs = predict_tflite_probs(fp32_path, val_ds)
    print("Evaluating TFLite FP16 on validation split...")
    fp16_probs = predict_tflite_probs(fp16_path, val_ds)
    print("Evaluating TFLite INT8 on validation split...")
    int8_probs = predict_tflite_probs(int8_path, val_ds)

    variants = [
        ("keras_original", "Keras Original", model_path, "keras", model, base_probs),
        ("keras_infer", "Keras Infer-Only", infer_keras_path, "keras", infer_model, infer_probs),
        ("tflite_fp32", "TFLite FP32", fp32_path, "tflite", None, fp32_probs),
        ("tflite_fp16", "TFLite FP16", fp16_path, "tflite", None, fp16_probs),
        ("tflite_int8", "TFLite INT8", int8_path, "tflite", None, int8_probs),
    ]

    orig_size_mb = get_file_size_mb(model_path)
    rows: List[Dict[str, object]] = []
    orig_cpu_ms: Optional[float] = None

    for key, label, path, kind, keras_obj, probs in variants:
        size_mb = get_file_size_mb(path)
        print(f"Benchmarking latency ({n_runs} runs) for {label}...")
        if kind == "keras":
            cpu_lat = measure_keras_latency_ms(
                keras_obj, sample_image, target_size=target_size, rescale=rescale, n_runs=n_runs, device="/CPU:0"
            )
            gpu_lat = (
                measure_keras_latency_ms(
                    keras_obj, sample_image, target_size=target_size, rescale=rescale, n_runs=n_runs, device="/GPU:0"
                )
                if has_gpu
                else None
            )
        else:
            cpu_lat = measure_tflite_latency_ms(
                path, sample_image, target_size=target_size, rescale=rescale, n_runs=n_runs
            )
            gpu_lat = None

        if orig_cpu_ms is None:
            orig_cpu_ms = cpu_lat["median_ms"]

        y_pred = (probs >= threshold).astype(int)
        m = compute_metrics(y_true, y_pred, y_prob=probs)
        diff = np.abs(probs - base_probs)

        row = {
            "variant": key,
            "label": label,
            "path": path.replace("\\", "/"),
            "size_mb": round(size_mb, 2),
            "size_reduction_x": round(orig_size_mb / size_mb, 2),
            "cpu_median_ms": cpu_lat["median_ms"],
            "cpu_mean_ms": cpu_lat["mean_ms"],
            "cpu_p95_ms": cpu_lat["p95_ms"],
            "cpu_speedup_x": round(orig_cpu_ms / cpu_lat["median_ms"], 2),
            "gpu_median_ms": gpu_lat["median_ms"] if gpu_lat else None,
            "accuracy": round(m["accuracy"], 4),
            "normal_recall": round(m["normal_recall"], 4),
            "recall": round(m["recall"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "kappa": round(m["kappa"], 4),
            "auc": round(m["auc"], 4),
            "mean_abs_prob_diff": round(float(np.mean(diff)), 6),
            "max_abs_prob_diff": round(float(np.max(diff)), 6),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
    df.to_csv(csv_out, index=False)

    payload = {
        "split": "val",
        "n_images": int(len(val_df)),
        "threshold": threshold,
        "latency_runs": n_runs,
        "cpu_threads": max(1, min(8, os.cpu_count() or 4)),
        "has_gpu": has_gpu,
        "results": rows,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_optimization_benchmark(df, out_path=plot_out)
    print(f"Saved optimization benchmark to {csv_out}, {json_out}, and {plot_out}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize final Keras model and benchmark size, speed, and metrics")
    parser.add_argument("--config", type=str, default="configs/exp_final.yaml")
    parser.add_argument("--model", type=str, default="models/final_model.keras")
    parser.add_argument("--out-dir", type=str, default="models/optimized")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    df = run_benchmark(
        config_path=args.config,
        model_path=args.model,
        out_dir=args.out_dir,
        data_root=args.data_root,
        threshold=args.threshold,
        n_runs=args.runs,
    )
    print(df[["label", "size_mb", "size_reduction_x", "cpu_median_ms", "cpu_speedup_x", "kappa", "recall", "auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
