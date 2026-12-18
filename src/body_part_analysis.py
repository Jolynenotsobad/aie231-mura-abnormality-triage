"""
body_part_analysis.py — Per-body-part validation breakdown across MURA models (Role 3).

Aggregates ``by_body_part`` metrics from ``experiments/eval/<run>/metrics.json``
across all 7 MURA upper-extremity body parts (XR_ELBOW through XR_WRIST), writes
``experiments/body_part_breakdown.csv``, and plots a grouped comparison chart at
``experiments/body_part_comparison.png``.

Usage:
    python -m src.body_part_analysis

Authors: Team — Baseline & Analysis Engineer work package (Role 3).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_RUNS: list[tuple[str, str]] = [
    ("Model A (CustomCNN, 3ep)", "model_a"),
    ("Model A (CustomCNN, 15ep)", "model_a_15ep"),
    ("Model B (ResNet-50 frozen)", "arch_base"),
    ("Model C (ResNet-50 fine-tuned)", "model_c_ablation_base"),
]

BODY_PART_COLUMNS = [
    "model",
    "run_id",
    "body_part",
    "n_images",
    "n_studies",
    "accuracy",
    "normal_recall",
    "recall",
    "macro_f1",
    "kappa",
    "auc",
    "study_kappa",
    "study_recall",
]


def collect_body_part_table(
    eval_dir: str = "experiments/eval",
    runs: Optional[list[tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Load per-body-part metrics from existing ``metrics.json`` files."""
    target_runs = runs if runs is not None else DEFAULT_RUNS
    rows: list[dict] = []

    for label, run_id in target_runs:
        metrics_path = os.path.join(eval_dir, run_id, "metrics.json")
        if not os.path.isfile(metrics_path):
            continue
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        by_part = data.get("by_body_part")
        if not by_part:
            continue

        for body_part, stats in sorted(by_part.items()):
            study = stats.get("study_level", {})
            rows.append(
                {
                    "model": label,
                    "run_id": run_id,
                    "body_part": body_part,
                    "n_images": int(stats.get("n_images", 0)),
                    "n_studies": int(stats.get("n_studies", 0)),
                    "accuracy": round(float(stats.get("accuracy", 0.0)), 4),
                    "normal_recall": round(float(stats.get("normal_recall", 0.0)), 4),
                    "recall": round(float(stats.get("recall", 0.0)), 4),
                    "macro_f1": round(float(stats.get("macro_f1", 0.0)), 4),
                    "kappa": round(float(stats.get("kappa", 0.0)), 4),
                    "auc": round(float(stats.get("auc", float("nan"))), 4),
                    "study_kappa": round(float(study.get("kappa", float("nan"))), 4),
                    "study_recall": round(float(study.get("recall", float("nan"))), 4),
                }
            )

    return pd.DataFrame(rows, columns=BODY_PART_COLUMNS)


def plot_body_part_comparison(
    df: pd.DataFrame,
    save_path: str = "experiments/body_part_comparison.png",
    show: bool = False,
):
    """Plot side-by-side Cohen's kappa and Abnormal Recall across MURA body parts."""
    if df.empty:
        raise ValueError("No per-body-part metrics available to plot.")

    body_parts = sorted(df["body_part"].unique())
    short_names = [bp.replace("XR_", "") for bp in body_parts]
    models = list(dict.fromkeys(df["model"].tolist()))

    x = np.arange(len(body_parts))
    width = min(0.8 / max(len(models), 1), 0.28)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    specs = [
        ("kappa", "Cohen's Kappa by Body Part (Validation)", "Cohen's Kappa"),
        ("recall", "Abnormal Recall by Body Part (Validation)", "Abnormal Recall"),
    ]

    for ax, (metric, title, ylabel) in zip(axes, specs):
        for idx, model_label in enumerate(models):
            sub = df[df["model"] == model_label].set_index("body_part")
            vals = [float(sub.loc[bp, metric]) if bp in sub.index else 0.0 for bp in body_parts]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=model_label)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize validation performance per MURA body part")
    parser.add_argument("--eval-dir", type=str, default="experiments/eval")
    parser.add_argument("--csv-out", type=str, default="experiments/body_part_breakdown.csv")
    parser.add_argument("--plot-out", type=str, default="experiments/body_part_comparison.png")
    args = parser.parse_args()

    df = collect_body_part_table(eval_dir=args.eval_dir)
    if df.empty:
        raise SystemExit(f"No metrics.json files with by_body_part found under {args.eval_dir}")

    parent = os.path.dirname(args.csv_out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    df.to_csv(args.csv_out, index=False)
    plot_body_part_comparison(df, save_path=args.plot_out, show=False)

    pivot = df.pivot(index="body_part", columns="model", values="kappa")
    print("\n=== Validation Cohen's Kappa by Body Part ===")
    print(pivot.round(4).to_string())
    print(f"\n[OK] Saved {args.csv_out} and {args.plot_out}")


if __name__ == "__main__":
    main()
