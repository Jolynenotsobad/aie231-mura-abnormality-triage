"""
evaluate.py — Metrics, confusion matrix, study-level aggregation, and ROC helpers.

Checkpoint 2 delivers full classification metric computation (including per-class
recall via sensitivity and specificity, macro-F1, Cohen's kappa, ROC-AUC, and
study-level aggregation).

Checkpoint 3 adds per-class precision/recall/F1, confusion matrix and ROC plots,
the 20 worst predictions, and evaluate_model() to run a trained Keras model on
the validation split. Usage:

    python -m src.evaluate --config configs/exp_resnet50_frozen.yaml --model models/model_b.keras --name model_b

Checkpoint 4 also saves P(abnormal) of every image and can score the Checkpoint 2 baselines:

    python -m src.evaluate --config configs/exp_baseline.yaml --baselines --split val

Authors: Team — Evaluation & Deployment Engineer work package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CLASS_NAMES = ["Normal", "Abnormal"]
EVAL_DIR = "experiments/eval"
TEST_EVAL_DIR = "experiments/eval_test"


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute the full set of binary classification triage metrics.

    Includes both per-class recalls:
      - ``recall`` (Abnormal / class-1 sensitivity)
      - ``normal_recall`` (Normal / class-0 specificity)

    Parameters
    ----------
    y_true : array-like
        Ground-truth binary labels (0 = normal, 1 = abnormal).
    y_pred : array-like
        Predicted binary labels (0 or 1).
    y_prob : array-like, optional
        Predicted probability for the positive (abnormal) class.

    Returns
    -------
    dict
        Dictionary mapping metric names to scalar float values.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "normal_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }

    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))

    return metrics


def evaluate_study_level(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Aggregate image-level probabilities to study-level predictions via mean pooling."""
    study_frame = pd.DataFrame(
        {
            "study_id": df["study_id"].values,
            "label": df["label"].values,
            "prob": np.asarray(y_prob),
        }
    )
    agg = study_frame.groupby("study_id", sort=False).agg(
        label=("label", "first"),
        prob=("prob", "mean"),
    )
    y_true_study = agg["label"].values
    y_prob_study = agg["prob"].values
    y_pred_study = (y_prob_study >= threshold).astype(int)
    return compute_metrics(y_true_study, y_pred_study, y_prob=y_prob_study)


def evaluate_by_body_part(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, dict]:
    """Compute image-level (and study-level when available) metrics per MURA body part."""
    probs = np.asarray(y_prob)
    clean_df = df.reset_index(drop=True)
    breakdown: Dict[str, dict] = {}
    for body_part, group in clean_df.groupby("body_part", sort=True):
        pos = group.index.to_numpy()
        sub_probs = probs[pos]
        sub_true = group["label"].values.astype(int)
        sub_pred = (sub_probs >= threshold).astype(int)
        entry: dict = {
            "n_images": int(len(group)),
            **compute_metrics(sub_true, sub_pred, y_prob=sub_probs),
        }
        if "study_id" in group.columns:
            entry["n_studies"] = int(group["study_id"].nunique())
            entry["study_level"] = evaluate_study_level(group, sub_probs, threshold=threshold)
        breakdown[str(body_part)] = entry
    return breakdown


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
) -> pd.DataFrame:
    """Evaluate classification metrics across candidate probability thresholds (validation only)."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    rows = []
    for thr in thresholds:
        y_pred = (y_prob_arr >= thr).astype(int)
        m = compute_metrics(y_true_arr, y_pred, y_prob=y_prob_arr)
        rows.append({"threshold": round(float(thr), 4), **m})
    return pd.DataFrame(rows)


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Print and return a scikit-learn classification report."""
    target_names = ["Normal (0)", "Abnormal (1)"]
    report = classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )
    print(report)
    return report


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return the 2x2 confusion matrix."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, dict]:
    """Precision, recall, F1 and support for each class."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    result = {}
    for i, name in enumerate(CLASS_NAMES):
        result[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
    return result


def plot_confusion_matrix(y_true, y_pred, title="Confusion matrix", save_path=None):
    """Plot the confusion matrix with counts and row percentages."""
    cm = get_confusion_matrix(y_true, y_pred)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    pct = cm / row_sums

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if pct[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1%})", ha="center", va="center", color=color)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curve(y_true, y_prob, title="ROC curve", save_path=None):
    """Plot the ROC curve and the AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def predict_probs(model, ds) -> np.ndarray:
    """Run a Keras model over a dataset and return P(abnormal) for each image."""
    out = np.asarray(model.predict(ds, verbose=0))
    # sigmoid model gives (N, 1), softmax model gives (N, 2)
    if out.ndim == 2 and out.shape[1] == 2:
        out = out[:, 1]
    return out.reshape(-1)


def save_probs(df: pd.DataFrame, y_prob: np.ndarray, csv_path: str) -> None:
    """Save P(abnormal) of every image (same columns as val_probs.csv of tune_threshold)."""
    out = df[["image_path", "study_id", "body_part", "label"]].reset_index(drop=True)
    out["prob_abnormal"] = np.asarray(y_prob, dtype=float)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    out.to_csv(csv_path, index=False)


def worst_predictions(df: pd.DataFrame, y_prob: np.ndarray, k: int = 20, threshold: float = 0.5) -> pd.DataFrame:
    """Return the k images where the model was most wrong.

    "Most wrong" = biggest distance between the true label and P(abnormal),
    e.g. an abnormal image predicted with P = 0.02.
    """
    cols = [c for c in ["image_path", "abs_path", "body_part", "study_id", "label"] if c in df.columns]
    out = df[cols].copy().reset_index(drop=True)
    out["prob_abnormal"] = np.asarray(y_prob, dtype=float)
    out["pred"] = (out["prob_abnormal"] >= threshold).astype(int)
    out["error"] = (out["label"] - out["prob_abnormal"]).abs()
    out = out.sort_values("error", ascending=False).head(k).reset_index(drop=True)
    return out


def show_worst_predictions(worst: pd.DataFrame, cols: int = 5, save_path=None):
    """Show the worst predictions as an image grid with their probabilities."""
    n = len(worst)
    rows = max(1, math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    path_col = "abs_path" if "abs_path" in worst.columns else "image_path"
    for ax, (_, row) in zip(axes, worst.iterrows()):
        with Image.open(row[path_col]) as img:
            ax.imshow(img.convert("L"), cmap="gray")
        true_name = CLASS_NAMES[int(row["label"])]
        pred_name = CLASS_NAMES[int(row["pred"])]
        title = f"true: {true_name}, pred: {pred_name}\nP(abnormal) = {row['prob_abnormal']:.3f}"
        if "body_part" in worst.columns:
            title += f"\n{row['body_part']}"
        ax.set_title(title, fontsize=8, color="red" if true_name != pred_name else "black")

    fig.suptitle(f"{n} worst predictions", fontsize=12)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def evaluate_model(
    model,
    ds,
    df: pd.DataFrame,
    name: str = "model",
    threshold: float = 0.5,
    out_dir: Optional[str] = None,
    show: bool = True,
    probs_path: Optional[str] = None,
):
    """Evaluate a trained model on a split (use validation, not test).

    ``ds`` must not be shuffled so the predictions line up with the rows of ``df``
    (this is the case for val_ds from data.make_tf_datasets).
    ``probs_path`` is an optional CSV for P(abnormal) of every image.

    Returns (results dict, dataframe of the 20 worst predictions).
    """
    y_prob = predict_probs(model, ds)
    if len(y_prob) != len(df):
        raise ValueError(f"got {len(y_prob)} predictions but df has {len(df)} rows")
    if probs_path:
        # saved before the metrics and plots, so an error there does not lose the predictions
        save_probs(df, y_prob, probs_path)

    y_true = df["label"].values.astype(int)
    y_pred = (y_prob >= threshold).astype(int)

    results = {"model": name, "threshold": threshold, "n_images": int(len(df))}
    results.update(compute_metrics(y_true, y_pred, y_prob=y_prob))
    results["per_class"] = per_class_metrics(y_true, y_pred)
    results["confusion_matrix"] = get_confusion_matrix(y_true, y_pred).tolist()
    if "study_id" in df.columns:
        results["study_level"] = evaluate_study_level(df, y_prob, threshold=threshold)
    if "body_part" in df.columns:
        results["by_body_part"] = evaluate_by_body_part(df, y_prob, threshold=threshold)

    worst = worst_predictions(df, y_prob, k=20, threshold=threshold)

    print(f"\n=== {name} ===")
    print(f"accuracy {results['accuracy']:.4f} | kappa {results['kappa']:.4f} | "
          f"abnormal recall {results['recall']:.4f} | auc {results.get('auc', float('nan')):.4f}")
    print_classification_report(y_true, y_pred)

    cm_path = roc_path = worst_path = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        cm_path = os.path.join(out_dir, "confusion_matrix.png")
        roc_path = os.path.join(out_dir, "roc_curve.png")
        worst_path = os.path.join(out_dir, "worst_predictions.png")

    figs = [plot_confusion_matrix(y_true, y_pred, title=f"{name} - confusion matrix", save_path=cm_path)]
    if "auc" in results:
        figs.append(plot_roc_curve(y_true, y_prob, title=f"{name} - ROC", save_path=roc_path))
    figs.append(show_worst_predictions(worst, save_path=worst_path))

    if out_dir:
        worst.to_csv(os.path.join(out_dir, "worst_predictions.csv"), index=False)
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    if show:
        plt.show()
    else:
        for fig in figs:
            plt.close(fig)

    return results, worst


def save_summary_row(results: dict, csv_path: str = os.path.join(EVAL_DIR, "val_results.csv")) -> None:
    """Add (or replace) one row per model in a summary CSV for the final comparison table."""
    keys = ["model", "n_images", "accuracy", "normal_recall", "precision", "recall",
            "f1", "macro_f1", "kappa", "auc"]
    row = {k: results.get(k) for k in keys}
    for k in keys[2:]:
        if row[k] is not None:
            row[k] = round(float(row[k]), 4)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if os.path.isfile(csv_path):
        table = pd.read_csv(csv_path)
        table = table[table["model"] != row["model"]]
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    else:
        table = pd.DataFrame([row])
    table.to_csv(csv_path, index=False)


def resolve_eval_paths(split: str, name: str) -> tuple[str, str]:
    """Return (out_dir, summary_csv_path) for 'val' or held-out 'test' evaluation."""
    if split == "val":
        return os.path.join(EVAL_DIR, name), os.path.join(EVAL_DIR, "val_results.csv")
    if split == "test":
        return os.path.join(TEST_EVAL_DIR, name), os.path.join(TEST_EVAL_DIR, "test_results.csv")
    raise ValueError(f"Unsupported split {split!r}. Choose 'val' or 'test'.")


def evaluate_baselines(train_df: pd.DataFrame, df: pd.DataFrame, split: str, seed: int = 42) -> list[dict]:
    """Fit the Checkpoint 2 baselines on train and evaluate them on a split at threshold 0.5."""
    from src.data import load_flattened_images
    from src.models import LogisticBaseline, MajorityBaseline

    X_train, y_train = load_flattened_images(train_df, size=(64, 64))
    X, _ = load_flattened_images(df, size=(64, 64))

    all_results = []
    for baseline in (
        MajorityBaseline(),
        LogisticBaseline(class_weight=None, seed=seed),
        LogisticBaseline(class_weight="balanced", seed=seed),
    ):
        baseline.fit(X_train, y_train)
        out_dir, summary_csv = resolve_eval_paths(split, baseline.name)
        results, _ = evaluate_model(
            _SklearnModel(baseline),
            X,
            df,
            name=baseline.name,
            out_dir=out_dir,
            show=False,
            probs_path=os.path.join(out_dir, f"{split}_probs.csv"),
        )
        save_summary_row(results, csv_path=summary_csv)
        all_results.append(results)
    return all_results


class _SklearnModel:
    """Gives a baseline the same predict() as a Keras softmax model."""

    def __init__(self, baseline) -> None:
        self.baseline = baseline

    def predict(self, X, verbose=0) -> np.ndarray:
        return self.baseline.predict_proba(X)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved model on the validation or held-out test split")
    parser.add_argument("--config", type=str, required=True, help="config used to train the model")
    parser.add_argument("--model", type=str, help="path to the saved .keras model")
    parser.add_argument("--baselines", action="store_true", help="evaluate the Checkpoint 2 baselines instead of --model")
    parser.add_argument("--name", type=str, default=None, help="name used for the output folder")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test"],
        default="val",
        help="Dataset split to evaluate ('val' for tuning/selection; 'test' ONCE after final freeze)",
    )
    args = parser.parse_args()
    if bool(args.model) == args.baselines:
        parser.error("give either --model or --baselines")

    from src.data import load_config, prepare_data

    cfg = load_config(args.config)
    if args.split == "test":
        print("\n[HELD-OUT TEST SPLIT] Running final frozen evaluation — do NOT tune on these results.")

    if args.baselines:
        data = prepare_data(cfg=cfg, data_root=args.data_root, build_tf=False)
        evaluate_baselines(data["train_df"], data[f"{args.split}_df"], args.split, seed=int(cfg.get("seed", 42)))
        print(f"saved the baselines to {os.path.dirname(resolve_eval_paths(args.split, 'x')[1])}")
        return

    import tensorflow as tf

    name = args.name or os.path.splitext(os.path.basename(args.model))[0]
    data = prepare_data(cfg=cfg, data_root=args.data_root, build_tf=True)
    model = tf.keras.models.load_model(args.model, compile=False)

    ds, df = data[f"{args.split}_ds"], data[f"{args.split}_df"]

    out_dir, summary_csv = resolve_eval_paths(args.split, name)
    results, _ = evaluate_model(
        model,
        ds,
        df,
        name=name,
        threshold=args.threshold,
        out_dir=out_dir,
        show=False,
        probs_path=os.path.join(out_dir, f"{args.split}_probs.csv"),
    )
    save_summary_row(results, csv_path=summary_csv)
    print(f"saved plots and metrics to {out_dir} (summary: {summary_csv})")


if __name__ == "__main__":
    main()
