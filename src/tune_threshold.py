"""
tune_threshold.py — Choose the decision threshold on the validation split.

Runs a saved model on val_ds once, saves the probabilities, then compares the
metrics at different thresholds (image level and study level). The test split is
never used here.

Suggested threshold: the one with the highest abnormal recall among those whose
kappa is at most --max-kappa-drop below the best kappa.

Usage:
    python -m src.tune_threshold --config configs/exp_resnet50_finetune.yaml --model models/model_c.keras --name model_c

    # change the thresholds later without running the model again
    python -m src.tune_threshold --probs experiments/eval/model_c/val_probs.csv --name model_c

Authors: Team — Evaluation & Deployment Engineer work package.
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import EVAL_DIR, evaluate_study_level, predict_probs, sweep_thresholds

THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def build_table(df: pd.DataFrame, y_prob, thresholds=THRESHOLDS) -> pd.DataFrame:
    """Metrics per threshold, with study-level kappa and recall as extra columns."""
    table = sweep_thresholds(df["label"].values, y_prob, thresholds=thresholds)
    study = [evaluate_study_level(df, y_prob, threshold=t) for t in thresholds]
    table["study_kappa"] = [s["kappa"] for s in study]
    table["study_recall"] = [s["recall"] for s in study]
    table["study_normal_recall"] = [s["normal_recall"] for s in study]
    return table


def pick_threshold(table: pd.DataFrame, max_kappa_drop: float = 0.02) -> float:
    """Highest abnormal recall without losing more than max_kappa_drop of the best kappa."""
    ok = table[table["kappa"] >= table["kappa"].max() - max_kappa_drop]
    # same recall -> keep the one with better kappa
    best = ok.sort_values(["recall", "kappa"], ascending=False).iloc[0]
    return float(best["threshold"])


def plot_thresholds(table: pd.DataFrame, chosen: float, title: str, save_path=None):
    """Plot kappa and the two recalls against the threshold."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(table["threshold"], table["recall"], marker="o", label="abnormal recall")
    ax.plot(table["threshold"], table["normal_recall"], marker="o", label="normal recall")
    ax.plot(table["threshold"], table["kappa"], marker="o", label="kappa")
    ax.axvline(chosen, linestyle="--", color="gray", label=f"suggested = {chosen:.2f}")
    ax.set_xlabel("Threshold on P(abnormal)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the decision threshold (validation only)")
    parser.add_argument("--config", type=str, help="config used to train the model")
    parser.add_argument("--model", type=str, help="path to the saved .keras model")
    parser.add_argument("--probs", type=str, help="saved val_probs.csv, used instead of running the model")
    parser.add_argument("--name", type=str, required=True, help="name of the output folder")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--max-kappa-drop", type=float, default=0.02)
    args = parser.parse_args()

    out_dir = os.path.join(EVAL_DIR, args.name)

    if args.probs:
        df = pd.read_csv(args.probs)
    else:
        if not (args.config and args.model):
            parser.error("give --config and --model, or --probs")
        import tensorflow as tf

        from src.data import load_config, prepare_data

        data = prepare_data(cfg=load_config(args.config), data_root=args.data_root, build_tf=True)
        model = tf.keras.models.load_model(args.model, compile=False)
        y_prob = predict_probs(model, data["val_ds"])
        df = data["val_df"][["image_path", "study_id", "body_part", "label"]].reset_index(drop=True)
        if len(y_prob) != len(df):
            raise ValueError(f"got {len(y_prob)} predictions but val_df has {len(df)} rows")
        df["prob_abnormal"] = y_prob
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "val_probs.csv"), index=False)

    table = build_table(df, np.asarray(df["prob_abnormal"], dtype=float))
    chosen = pick_threshold(table, args.max_kappa_drop)

    os.makedirs(out_dir, exist_ok=True)
    table.round(4).to_csv(os.path.join(out_dir, "threshold_sweep.csv"), index=False)
    fig = plot_thresholds(table, chosen, f"{args.name} - threshold (validation)",
                          os.path.join(out_dir, "threshold_sweep.png"))
    plt.close(fig)

    cols = ["threshold", "accuracy", "recall", "normal_recall", "precision", "macro_f1",
            "kappa", "study_recall", "study_kappa"]
    print(table[cols].round(4).to_string(index=False))
    print(f"\nsuggested threshold: {chosen:.2f}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
