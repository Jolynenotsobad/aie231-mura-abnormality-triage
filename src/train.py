"""
train.py — Unified training entry point and experiment logger for MURA triage.

Supports two modes:
  1. Checkpoint 2 baselines (``--baseline``):
       Runs ``MajorityBaseline`` and ``LogisticBaseline`` (unweighted vs balanced)
       on the full patient-grouped validation split.
  2. Milestone 3+ neural models (default):
       Reads a model config (``configs/exp_*.yaml``), loads leak-free
       ``tf.data.Dataset`` pipelines, builds Model A / B / C from ``src.models``,
       trains on ``train_ds`` with ``val_ds`` early stopping (never touching
       ``test_ds``), saves the ``.keras`` checkpoint, plots learning curves,
       and logs the run to ``experiments/log.csv``.

Usage:
    python -m src.train --config configs/exp_baseline.yaml --baseline
    python -m src.train --config configs/exp_custom_cnn.yaml
    python -m src.train --config configs/exp_resnet50_frozen.yaml
    python -m src.train --config configs/exp_resnet50_finetune.yaml

Authors: Team — Tech Lead work package.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import time
from datetime import datetime
from typing import Any, Callable, Optional

from src.data import load_config, load_flattened_images, prepare_data, set_global_seed
from src.evaluate import evaluate_study_level, print_classification_report
from src.models import LogisticBaseline, MajorityBaseline

BASELINE_LOG_PATH = "experiments/experiment_log.csv"
BASELINE_LOG_FIELDS = [
    "run_id",
    "date",
    "author",
    "model",
    "hyperparameters",
    "seed",
    "train_time_s",
    "parameters",
    "train_accuracy",
    "train_kappa",
    "val_accuracy",
    "val_normal_recall",
    "val_precision",
    "val_recall",
    "val_f1",
    "val_macro_f1",
    "val_kappa",
    "val_auc",
    "notes",
]

NN_LOG_PATH = "experiments/log.csv"
NN_LOG_FIELDS = [
    "run_id",
    "date",
    "author",
    "model",
    "hyperparameters",
    "seed",
    "training_time",
    "parameters",
    "train_loss",
    "train_metric",
    "val_loss",
    "val_metric",
]


# ════════════════════════════════════════════════════════════
#  CHECKPOINT 2: BASELINE EVALUATION
# ════════════════════════════════════════════════════════════


def run_baselines(cfg: dict, data_root: Optional[str] = None) -> list[dict]:
    """Run all Checkpoint 2 baselines on the full patient-grouped validation split."""
    data = prepare_data(cfg=cfg, data_root=data_root, build_tf=False)
    train_df = data["train_df"]
    val_df = data["val_df"]
    test_df = data["test_df"]
    seed = int(cfg.get("seed", 42))

    print("Data preparation summary:")
    print(f"  Data root        : {data['data_root']}")
    print(f"  Cleaning report  : {data['cleaning_report']}")
    print(
        f"  Split images     : train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,} (held out)"
    )
    print(f"  Train class wts  : { {k: round(v, 4) for k, v in data['class_weights'].items()} }")

    print("\nLoading 64x64 grayscale pixels for full train & validation splits ...")
    t_load = time.time()
    X_train, y_train = load_flattened_images(train_df, size=(64, 64))
    X_val, y_val = load_flattened_images(val_df, size=(64, 64))
    print(f"  Loaded X_train {X_train.shape}, X_val {X_val.shape} in {time.time() - t_load:.2f}s")

    runs = [
        (
            "baseline_majority",
            MajorityBaseline(),
            {"strategy": "most_frequent"},
            0,
            "Trivial majority-class floor (Checkpoint 2)",
        ),
        (
            "baseline_logreg_unweighted",
            LogisticBaseline(C=0.01, max_iter=1000, class_weight=None, seed=seed),
            {"input": "64x64_gray", "scaler": "StandardScaler", "C": 0.01, "class_weight": None},
            X_train.shape[1] + 1,
            "Learned linear baseline without imbalance handling (Checkpoint 2)",
        ),
        (
            "baseline_logreg_balanced",
            LogisticBaseline(C=0.01, max_iter=1000, class_weight="balanced", seed=seed),
            {"input": "64x64_gray", "scaler": "StandardScaler", "C": 0.01, "class_weight": "balanced"},
            X_train.shape[1] + 1,
            "Learned linear baseline with balanced class weights (Checkpoint 2)",
        ),
    ]

    logged_rows: list[dict] = []
    for run_id, model, hparams, n_params, notes in runs:
        print(f"\n══ {model.name} ({run_id}) ══")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = round(time.time() - t0, 2)

        train_metrics = model.evaluate(X_train, y_train)
        val_metrics = model.evaluate(X_val, y_val)
        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = model.predict(X_val)
        study_metrics = evaluate_study_level(val_df, val_probs)

        _print_metrics(val_metrics, train_time=train_time, study_metrics=study_metrics)
        print_classification_report(y_val, val_preds)

        row = {
            "run_id": run_id,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "author": "team",
            "model": model.name,
            "hyperparameters": json.dumps(hparams),
            "seed": seed,
            "train_time_s": train_time,
            "parameters": n_params,
            "train_accuracy": round(train_metrics["accuracy"], 4),
            "train_kappa": round(train_metrics["kappa"], 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_normal_recall": round(val_metrics["normal_recall"], 4),
            "val_precision": round(val_metrics["precision"], 4),
            "val_recall": round(val_metrics["recall"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_kappa": round(val_metrics["kappa"], 4),
            "val_auc": round(val_metrics.get("auc", 0.5), 4),
            "notes": notes,
        }
        logged_rows.append(row)

    _upsert_experiment_log(logged_rows)
    return logged_rows


def _print_metrics(
    m: dict,
    train_time: float,
    study_metrics: Optional[dict] = None,
) -> None:
    """Pretty-print image-level and optional study-level triage metrics."""
    print(f"  Accuracy        : {m['accuracy']:.4f}")
    print(f"  Normal Recall   : {m['normal_recall']:.4f}")
    print(f"  Abnormal Recall : {m['recall']:.4f}")
    print(f"  Precision       : {m['precision']:.4f}")
    print(f"  F1 (Abnormal)   : {m['f1']:.4f}")
    print(f"  Macro-F1        : {m['macro_f1']:.4f}")
    print(f"  Cohen kappa (k) : {m['kappa']:.4f}")
    print(f"  ROC-AUC         : {m.get('auc', 0.5):.4f}")
    print(f"  Train time      : {train_time:.2f}s")
    if study_metrics is not None:
        print(
            f"  [Study-level]   : Acc={study_metrics['accuracy']:.4f}, "
            f"Rec={study_metrics['recall']:.4f}, "
            f"MacroF1={study_metrics['macro_f1']:.4f}, "
            f"Kappa={study_metrics['kappa']:.4f}, "
            f"AUC={study_metrics.get('auc', 0.5):.4f}"
        )


def _upsert_experiment_log(rows: list[dict], log_path: str = BASELINE_LOG_PATH) -> None:
    """Write or update baseline experiment rows in ``experiments/experiment_log.csv``."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    existing: list[dict] = []
    if os.path.isfile(log_path):
        with open(log_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == BASELINE_LOG_FIELDS:
                incoming_ids = {r["run_id"] for r in rows}
                existing = [r for r in reader if r.get("run_id") not in incoming_ids]

    all_rows = existing + rows
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BASELINE_LOG_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n[OK] Logged {len(rows)} baseline runs to {log_path}")


# ════════════════════════════════════════════════════════════
#  MILESTONE 3+: NEURAL NETWORK TRAINING
# ════════════════════════════════════════════════════════════


def build_optimizer(name: str, learning_rate: float) -> Any:
    """Instantiate a Keras optimizer by config name (``sgd``, ``sgd_momentum``, ``adam``)."""
    import tensorflow as tf

    opt = name.strip().lower()
    if opt == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.0)
    if opt in ("sgd_momentum", "sgd+momentum"):
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    if opt == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    raise ValueError(f"Unsupported optimizer {name!r}. Choose from: sgd, sgd_momentum, adam.")


def resolve_model_builder(model_name: str) -> Callable[..., Any]:
    """Look up the model builder function in ``src.models`` for a config's ``model.name``."""
    import src.models as models_mod

    aliases = {
        "custom_cnn": "build_model_a",
        "model_a": "build_model_a",
        "resnet50_frozen": "build_model_b",
        "vgg16_frozen": "build_model_b",
        "model_b": "build_model_b",
        "resnet50_finetune": "build_model_c",
        "vgg16_finetune": "build_model_c",
        "model_c": "build_model_c",
    }
    key = model_name.strip().lower()
    fn_name = aliases.get(key)
    if fn_name is None:
        raise ValueError(f"Unknown model.name {model_name!r} in config.")

    builder = getattr(models_mod, fn_name, None)
    if builder is None:
        raise NotImplementedError(
            f"src.models.{fn_name}() is not implemented yet. "
            "Merge Member 3 (Model A) or Member 4 (Models B & C) into src/models.py first."
        )
    return builder


def _build_keras_model(builder: Callable[..., Any], cfg: dict) -> Any:
    """Call ``builder`` with input_shape and optional config kwargs if accepted."""
    import inspect

    img_h, img_w = cfg["image"]["target_size"]
    input_shape = (int(img_h), int(img_w), 3)
    model_cfg = cfg.get("model", {})
    sig = inspect.signature(builder)
    kwargs: dict[str, Any] = {}
    if "input_shape" in sig.parameters:
        kwargs["input_shape"] = input_shape
    if "filters" in sig.parameters and "filters" in model_cfg:
        kwargs["filters"] = tuple(int(f) for f in model_cfg["filters"])
    if "dense_units" in sig.parameters and "dense_units" in model_cfg:
        kwargs["dense_units"] = int(model_cfg["dense_units"])
    if "dropout_rate" in sig.parameters and "dropout_rate" in model_cfg:
        kwargs["dropout_rate"] = float(model_cfg["dropout_rate"])
    if "activation" in sig.parameters and "activation" in model_cfg:
        kwargs["activation"] = str(model_cfg["activation"])
    if "unfreeze_from" in sig.parameters and "unfreeze_from" in model_cfg:
        kwargs["unfreeze_from"] = model_cfg["unfreeze_from"]
    if "cfg" in sig.parameters:
        kwargs["cfg"] = cfg
    return builder(**kwargs)


def _log_nn_run(
    run_id: str,
    author: str,
    model_name: str,
    hyperparameters: dict,
    seed: int,
    training_time_sec: float,
    param_count: int,
    train_loss: float,
    train_metric: float,
    val_loss: float,
    val_metric: float,
    log_path: str = NN_LOG_PATH,
) -> str:
    """Log a neural network run using ``src.logger.log_experiment`` if available."""
    if importlib.util.find_spec("src.logger") is not None:
        from src.logger import log_experiment

        return log_experiment(
            run_id=run_id,
            author=author,
            model_name=model_name,
            hyperparameters=hyperparameters,
            seed=seed,
            training_time_sec=training_time_sec,
            param_count=param_count,
            train_loss=train_loss,
            train_metric=train_metric,
            val_loss=val_loss,
            val_metric=val_metric,
            log_path=log_path,
        )

    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    file_exists = os.path.isfile(log_path)
    row = {
        "run_id": run_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "author": author,
        "model": model_name,
        "hyperparameters": json.dumps(hyperparameters, ensure_ascii=False),
        "seed": seed,
        "training_time": round(float(training_time_sec), 2),
        "parameters": int(param_count),
        "train_loss": round(float(train_loss), 4),
        "train_metric": round(float(train_metric), 4),
        "val_loss": round(float(val_loss), 4),
        "val_metric": round(float(val_metric), 4),
    }
    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=NN_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return log_path


def _save_learning_curves(history_dict: dict, title: str, save_path: str) -> None:
    """Save training vs validation curves using ``src.logger`` or matplotlib fallback."""
    if importlib.util.find_spec("src.logger") is not None:
        from src.logger import plot_training_curves

        plot_training_curves(
            history_dict, title=title, metric_key="accuracy", save_path=save_path
        )
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history_dict.get("loss", []), marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    if "accuracy" in history_dict:
        axes[1].plot(epochs, history_dict["accuracy"], marker="o", label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def run_training(
    cfg: dict,
    data_root: Optional[str] = None,
    author: Optional[str] = None,
    run_id: Optional[str] = None,
) -> dict:
    """Train a configured Keras model on MURA train_ds, validate on val_ds, save & log."""
    import tensorflow as tf

    import src.data as data_mod

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    # Use Member 2's get_datasets() if merged, otherwise prepare_data(..., build_tf=True)
    if hasattr(data_mod, "get_datasets"):
        data = data_mod.get_datasets(config=cfg, data_root=data_root, build_tf=True)
    else:
        data = prepare_data(cfg=cfg, data_root=data_root, build_tf=True)

    train_ds = data["train_ds"]
    val_ds = data["val_ds"]
    use_cw = bool(cfg.get("imbalance", {}).get("use_class_weights", True))
    class_weights = data["class_weights"] if use_cw else None

    model_cfg = cfg.get("model", {})
    train_cfg = cfg["training"]
    log_cfg = cfg.get("logging", {})

    model_name = model_cfg["name"]
    opt_name = train_cfg.get("optimizer", "adam")
    lr = float(train_cfg.get("learning_rate", 1e-3))
    epochs = int(train_cfg.get("epochs", 5))
    batch_size = int(train_cfg.get("batch_size", 32))

    builder = resolve_model_builder(model_name)
    model = _build_keras_model(builder, cfg)
    optimizer = build_optimizer(opt_name, lr)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = []
    es_cfg = train_cfg.get("early_stopping", {})
    if es_cfg:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=es_cfg.get("monitor", "val_loss"),
                patience=int(es_cfg.get("patience", 3)),
                restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
            )
        )

    print(f"Training {model_name} (epochs={epochs}, batch_size={batch_size}, opt={opt_name}, lr={lr}) ...")
    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - t0

    save_path = model_cfg.get("save_path", f"models/{model_name}.keras")
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    model.save(save_path)
    print(f"[OK] Saved trained model to {save_path}")

    h = history.history
    resolved_run_id = run_id or log_cfg.get("run_id") or f"{model_name}_{opt_name}"
    resolved_author = author or log_cfg.get("author", "team")
    resolved_log_path = log_cfg.get("log_path", NN_LOG_PATH)

    hparams = {
        "optimizer": opt_name,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "class_weights": use_cw,
        "augment": bool(cfg.get("augmentation", {}).get("enabled", False)),
    }
    if "dropout_rate" in model_cfg:
        hparams["dropout_rate"] = float(model_cfg["dropout_rate"])
    if "activation" in model_cfg:
        hparams["activation"] = str(model_cfg["activation"])
    if "dense_units" in model_cfg:
        hparams["dense_units"] = int(model_cfg["dense_units"])
    if "filters" in model_cfg:
        hparams["filters"] = [int(f) for f in model_cfg["filters"]]
    _log_nn_run(
        run_id=resolved_run_id,
        author=resolved_author,
        model_name=model_name,
        hyperparameters=hparams,
        seed=seed,
        training_time_sec=elapsed,
        param_count=model.count_params(),
        train_loss=h["loss"][-1],
        train_metric=h["accuracy"][-1],
        val_loss=h["val_loss"][-1],
        val_metric=h["val_accuracy"][-1],
        log_path=resolved_log_path,
    )

    curve_path = f"experiments/curves_{resolved_run_id}.png"
    _save_learning_curves(h, title=f"{model_name} ({opt_name})", save_path=curve_path)

    import pandas as pd

    hist_dir = os.path.join("experiments", "history")
    os.makedirs(hist_dir, exist_ok=True)
    hist_df = pd.DataFrame(h)
    hist_df.insert(0, "epoch", range(len(hist_df)))
    hist_path = os.path.join(hist_dir, f"{resolved_run_id}.csv")
    hist_df.to_csv(hist_path, index=False)

    print(f"[OK] Logged run '{resolved_run_id}' to {resolved_log_path}, history to {hist_path}, and curves to {curve_path}")

    return {
        "run_id": resolved_run_id,
        "model_name": model_name,
        "parameters": int(model.count_params()),
        "training_time_s": round(elapsed, 2),
        "val_loss": float(h["val_loss"][-1]),
        "val_accuracy": float(h["val_accuracy"][-1]),
        "val_recall": float(h.get("val_recall", [0.0])[-1]),
        "save_path": save_path,
        "curve_path": curve_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for training, sweeps, and ablations."""
    parser = argparse.ArgumentParser(description="Train MURA triage models")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config file")
    parser.add_argument("--baseline", action="store_true", help="Run baseline models only (Checkpoint 2)")
    parser.add_argument("--data-root", type=str, default=None, help="Override path to MURA-v1.1 directory")
    parser.add_argument("--author", type=str, default=None, help="Author name for experiment log")
    parser.add_argument("--run-id", type=str, default=None, help="Run ID for experiment log")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--optimizer", type=str, default=None, help="Override optimizer (sgd, sgd_momentum, adam)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class weights")
    parser.add_argument("--no-augment", action="store_true", help="Disable training data augmentation")
    parser.add_argument("--dropout", type=float, default=None, help="Override model dropout_rate (e.g. 0.0, 0.3, 0.5)")
    parser.add_argument("--activation", type=str, default=None, help="Override hidden activation (relu, tanh, sigmoid)")
    parser.add_argument("--dense-units", type=int, default=None, help="Override hidden dense layer units")
    parser.add_argument(
        "--filters",
        type=str,
        default=None,
        help="Comma-separated conv filter counts for CustomCNN (e.g. 16,32,64)",
    )
    parser.add_argument("--save-path", type=str, default=None, help="Override saved .keras checkpoint path")
    return parser


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply Phase 3/4 CLI overrides onto a loaded config dictionary."""
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.lr is not None:
        cfg.setdefault("training", {})["learning_rate"] = args.lr
    if args.optimizer is not None:
        cfg.setdefault("training", {})["optimizer"] = args.optimizer
    if args.batch_size is not None:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.no_class_weights:
        cfg.setdefault("imbalance", {})["use_class_weights"] = False
    if args.no_augment:
        cfg.setdefault("augmentation", {})["enabled"] = False
    if args.dropout is not None:
        cfg.setdefault("model", {})["dropout_rate"] = args.dropout
    if args.activation is not None:
        cfg.setdefault("model", {})["activation"] = args.activation
    if args.dense_units is not None:
        cfg.setdefault("model", {})["dense_units"] = args.dense_units
    if args.filters is not None:
        parsed_filters = [int(tok.strip()) for tok in args.filters.split(",") if tok.strip()]
        if not parsed_filters or any(f <= 0 for f in parsed_filters):
            raise ValueError(f"--filters must be positive comma-separated integers, got {args.filters!r}")
        cfg.setdefault("model", {})["filters"] = parsed_filters
    if args.save_path is not None:
        cfg.setdefault("model", {})["save_path"] = args.save_path
    elif args.run_id is not None:
        cfg.setdefault("model", {})["save_path"] = f"models/{args.run_id}.keras"
    return cfg


def main() -> None:
    """CLI entry point for baseline and neural network training."""
    args = build_arg_parser().parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args)

    set_global_seed(int(cfg.get("seed", 42)))

    if args.baseline:
        run_baselines(cfg, data_root=args.data_root)
    else:
        run_training(cfg, data_root=args.data_root, author=args.author, run_id=args.run_id)


if __name__ == "__main__":
    main()
