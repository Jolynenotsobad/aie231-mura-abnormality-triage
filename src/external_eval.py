"""
external_eval.py — Cross-benchmark and second-dataset generalization evaluation (Bonus).

Evaluates the frozen final model (``models/final_model.keras`` at the frozen
operating threshold ``0.45``) with zero retraining or threshold re-tuning on:

  1. Official MURA v1.1 Validation Benchmark (``valid/``, 3,197 images, 1,199 studies,
     783 disjoint patients, untouched during training and model selection).
  2. FracAtlas (Abedeen et al., Scientific Data 2023; 4,083 musculoskeletal X-rays
     collected from 3 hospitals in Bangladesh) — testing true cross-hospital,
     cross-country generalization across upper-limb (hand, shoulder) and
     out-of-domain lower-limb (leg, hip) radiographs, plus quantitatively verifying
     the metal-hardware false-positive confounding hypothesis discovered in MURA
     error analysis.

Usage:
    python -m src.external_eval \
        --config configs/exp_final.yaml \
        --model models/final_model.keras \
        --mura-root ~/MURA-v1.1 \
        --fracatlas-root ~/FracAtlas/FracAtlas \
        --threshold 0.45
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import (
    compute_metrics,
    evaluate_by_body_part,
    evaluate_study_level,
    plot_confusion_matrix,
    plot_roc_curve,
)


def load_mura_official_valid(mura_root: str) -> pd.DataFrame:
    """Load the untouched official MURA v1.1 validation split."""
    from src.data import _extract_meta

    img_csv = os.path.join(mura_root, "valid_image_paths.csv")
    lbl_csv = os.path.join(mura_root, "valid_labeled_studies.csv")
    if not os.path.isfile(img_csv) or not os.path.isfile(lbl_csv):
        raise FileNotFoundError(f"MURA valid CSVs not found under {mura_root}")

    img_df = pd.read_csv(img_csv, header=None, names=["rel_path"])
    lbl_df = pd.read_csv(lbl_csv, header=None, names=["study_dir", "label"])
    study_to_label = dict(zip(lbl_df["study_dir"].str.strip(), lbl_df["label"].astype(int)))

    rows = []
    parent_dir = os.path.dirname(os.path.abspath(mura_root))
    for rel in img_df["rel_path"].str.strip():
        meta = _extract_meta(rel)
        study_dir = os.path.dirname(rel).replace("\\", "/") + "/"
        label = study_to_label.get(study_dir, meta["label"])
        abs_path = os.path.join(parent_dir, rel)
        if not os.path.isfile(abs_path):
            # Fallback if rel starts with MURA-v1.1/ and mura_root is named differently
            sub = rel.split("/", 1)[1] if rel.startswith("MURA-v1.1/") else rel
            abs_path = os.path.join(mura_root, sub)
        rows.append(
            {
                "image_path": rel,
                "abs_path": abs_path,
                "body_part": meta["body_part"],
                "patient_id": meta["patient_id"],
                "study_id": meta["study_id"],
                "label": int(label),
            }
        )
    return pd.DataFrame(rows)


def load_fracatlas_dataframe(fracatlas_root: str) -> pd.DataFrame:
    """Load FracAtlas metadata and resolve image paths for Fractured / Non_fractured."""
    csv_path = os.path.join(fracatlas_root, "dataset.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"FracAtlas dataset.csv not found under {fracatlas_root}")

    df = pd.read_csv(csv_path)
    frac_dir = os.path.join(fracatlas_root, "images", "Fractured")
    non_frac_dir = os.path.join(fracatlas_root, "images", "Non_fractured")

    abs_paths: List[str] = []
    valid_mask: List[bool] = []
    for _, row in df.iterrows():
        img_id = str(row["image_id"]).strip()
        p1 = os.path.join(frac_dir if int(row["fractured"]) == 1 else non_frac_dir, img_id)
        p2 = os.path.join(non_frac_dir if int(row["fractured"]) == 1 else frac_dir, img_id)
        if os.path.isfile(p1) and os.path.getsize(p1) > 0:
            abs_paths.append(p1)
            valid_mask.append(True)
        elif os.path.isfile(p2) and os.path.getsize(p2) > 0:
            abs_paths.append(p2)
            valid_mask.append(True)
        else:
            abs_paths.append("")
            valid_mask.append(False)

    out = df.loc[valid_mask].copy().reset_index(drop=True)
    out["abs_path"] = [p for p, ok in zip(abs_paths, valid_mask) if ok]
    out["label"] = out["fractured"].astype(int)
    out["upper_limb"] = ((out["hand"] == 1) | (out["shoulder"] == 1)).astype(int)
    out["lower_limb"] = ((out["leg"] == 1) | (out["hip"] == 1)).astype(int)
    return out


def _make_eval_dataset(
    abs_paths: List[str],
    labels: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    rescale: float = 1.0 / 255.0,
    batch_size: int = 32,
):
    """Build a deterministic tf.data.Dataset with the exact training/inference preprocessing."""
    import tensorflow as tf

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, list(target_size))
        img = tf.cast(img, tf.float32) * rescale
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((abs_paths, labels))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def _make_pil_eval_dataset(
    abs_paths: List[str],
    labels: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    rescale: float = 1.0 / 255.0,
    batch_size: int = 32,
):
    """Build a deterministic dataset via Pillow (tolerating truncated JPEGs in external datasets).

    Returns ``(tf_dataset, valid_indices)`` so any completely corrupt image is skipped cleanly.
    """
    import tensorflow as tf
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    w, h = target_size[1], target_size[0]
    valid_indices: List[int] = []
    valid_paths: List[str] = []
    valid_labels: List[int] = []

    for idx, (p, lbl) in enumerate(zip(abs_paths, labels)):
        try:
            with Image.open(p) as im:
                im.convert("RGB").load()
            valid_indices.append(idx)
            valid_paths.append(p)
            valid_labels.append(int(lbl))
        except Exception:
            continue

    def _gen():
        for p, lbl in zip(valid_paths, valid_labels):
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.float32) * rescale
            yield arr, lbl

    ds = tf.data.Dataset.from_generator(
        _gen,
        output_signature=(
            tf.TensorSpec(shape=(target_size[0], target_size[1], 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, valid_indices


def compute_hardware_confounding(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float = 0.45,
) -> Dict[str, Dict[str, float]]:
    """Measure false-positive rate on non-fractured FracAtlas X-rays with vs. without hardware."""
    non_frac = df["label"].values == 0
    hw = df["hardware"].values == 1

    out: Dict[str, Dict[str, float]] = {}
    for name, mask in [
        ("non_fractured_no_hardware", non_frac & (~hw)),
        ("non_fractured_with_hardware", non_frac & hw),
    ]:
        n = int(mask.sum())
        if n == 0:
            out[name] = {"n": 0, "fpr": float("nan"), "mean_prob": float("nan")}
        else:
            p = probs[mask]
            out[name] = {
                "n": n,
                "fpr": round(float((p >= threshold).mean()), 4),
                "mean_prob": round(float(p.mean()), 4),
            }
    return out


def plot_external_generalization(
    summary_df: pd.DataFrame,
    by_region: Dict[str, Dict[str, float]],
    out_path: str = "experiments/external_eval/external_generalization.png",
) -> str:
    """Plot cross-benchmark generalization and FracAtlas per-region domain-shift breakdown."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))

    # Left panel: ROC-AUC, Recall & Kappa across benchmarks
    x = np.arange(len(summary_df))
    w = 0.27
    b_auc = axes[0].bar(x - w, summary_df["auc"], width=w, label="ROC-AUC", color="#2b5c8f")
    b_rec = axes[0].bar(x, summary_df["recall"], width=w, label="Abnormal/Fracture Recall", color="#e07b39")
    b_kap = axes[0].bar(x + w, summary_df["kappa"], width=w, label="Cohen's Kappa", color="#55a868")
    axes[0].set_title("In-Distribution vs. Second-Dataset Generalization (thr=0.45)")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary_df["dataset"], rotation=18, ha="right", fontsize=8.3)
    axes[0].set_ylim(0.0, 1.04)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    for bars in (b_auc, b_rec, b_kap):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
            )

    # Right panel: FracAtlas per-region breakdown (AUC, Recall, Normal Recall)
    region_order = [r for r in ("leg", "hand", "hip", "shoulder") if r in by_region]
    reg_labels = [f"{r.capitalize()}\n(n={by_region[r]['n_images']})" for r in region_order]
    reg_auc = [by_region[r]["auc"] for r in region_order]
    reg_rec = [by_region[r]["recall"] for r in region_order]
    reg_nrec = [by_region[r]["normal_recall"] for r in region_order]

    x2 = np.arange(len(region_order))
    b1 = axes[1].bar(x2 - 0.26, reg_auc, width=0.25, label="ROC-AUC", color="#2b5c8f")
    b2 = axes[1].bar(x2, reg_rec, width=0.25, label="Fracture Recall", color="#e07b39")
    b3 = axes[1].bar(x2 + 0.26, reg_nrec, width=0.25, label="Normal Recall", color="#8172b2")
    axes[1].set_title("FracAtlas Cross-Hospital Breakdown by Anatomical Region")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(reg_labels, fontsize=8.8)
    axes[1].set_ylim(0.0, 1.04)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_external_eval(
    config_path: str,
    model_path: str,
    mura_root: str,
    fracatlas_root: str,
    threshold: float = 0.45,
    out_dir: str = "experiments/external_eval",
    internal_test_metrics_path: str = "experiments/eval_test/final_model/metrics.json",
) -> pd.DataFrame:
    """Run external evaluation on official MURA valid and FracAtlas."""
    import tensorflow as tf
    from src.data import load_config

    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config(config_path)
    img_cfg = cfg.get("image", {})
    target_size = tuple(img_cfg.get("target_size", (224, 224)))
    rescale = float(img_cfg.get("rescale", 1.0 / 255.0))
    batch_size = int(cfg.get("training", {}).get("batch_size", 32))

    print(f"Loading frozen model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    summary_rows: List[Dict[str, object]] = []
    report_json: Dict[str, object] = {"threshold": threshold, "model": model_path}

    # Reference row from locked internal MURA test split (if present)
    if os.path.isfile(internal_test_metrics_path):
        with open(internal_test_metrics_path, "r", encoding="utf-8") as f:
            im = json.load(f)
        summary_rows.append(
            {
                "dataset": "MURA Internal Test",
                "n_images": int(im["n_images"]),
                "pos_rate": round(im["per_class"]["Abnormal"]["support"] / im["n_images"], 4),
                "accuracy": round(im["accuracy"], 4),
                "normal_recall": round(im["normal_recall"], 4),
                "recall": round(im["recall"], 4),
                "macro_f1": round(im["macro_f1"], 4),
                "kappa": round(im["kappa"], 4),
                "auc": round(im["auc"], 4),
            }
        )

    # 1. Official MURA v1.1 Validation Benchmark
    print(f"Evaluating on Official MURA Valid ({mura_root})...")
    mura_df = load_mura_official_valid(mura_root)
    mura_ds = _make_eval_dataset(
        mura_df["abs_path"].tolist(), mura_df["label"].values, target_size, rescale, batch_size
    )
    mura_probs = model.predict(mura_ds, verbose=0).reshape(-1).astype(np.float64)
    mura_pred = (mura_probs >= threshold).astype(int)
    mura_img_m = compute_metrics(mura_df["label"].values, mura_pred, y_prob=mura_probs)
    mura_study_m = evaluate_study_level(mura_df, mura_probs, threshold=threshold)
    mura_parts = evaluate_by_body_part(mura_df, mura_probs, threshold=threshold)

    plot_confusion_matrix(
        mura_df["label"].values,
        mura_pred,
        title="Official MURA Valid — Confusion Matrix",
        save_path=os.path.join(out_dir, "mura_valid_confusion_matrix.png"),
    )
    plot_roc_curve(
        mura_df["label"].values,
        mura_probs,
        title="Official MURA Valid — ROC Curve",
        save_path=os.path.join(out_dir, "mura_valid_roc.png"),
    )

    summary_rows.append(
        {
            "dataset": "MURA Official Valid",
            "n_images": int(len(mura_df)),
            "pos_rate": round(float(mura_df["label"].mean()), 4),
            "accuracy": round(mura_img_m["accuracy"], 4),
            "normal_recall": round(mura_img_m["normal_recall"], 4),
            "recall": round(mura_img_m["recall"], 4),
            "macro_f1": round(mura_img_m["macro_f1"], 4),
            "kappa": round(mura_img_m["kappa"], 4),
            "auc": round(mura_img_m["auc"], 4),
        }
    )
    report_json["mura_official_valid"] = {
        "n_images": int(len(mura_df)),
        "n_studies": int(mura_df["study_id"].nunique()),
        "n_patients": int(mura_df["patient_id"].nunique()),
        "image_level": mura_img_m,
        "study_level": mura_study_m,
        "by_body_part": mura_parts,
    }

    # 2. FracAtlas Cross-Hospital Dataset (Bangladesh)
    print(f"Evaluating on FracAtlas ({fracatlas_root})...")
    fa_df = load_fracatlas_dataframe(fracatlas_root)
    fa_ds, valid_idx = _make_pil_eval_dataset(
        fa_df["abs_path"].tolist(), fa_df["label"].values, target_size, rescale, batch_size
    )
    n_corrupt = len(fa_df) - len(valid_idx)
    if n_corrupt > 0:
        print(f"  Skipped {n_corrupt} unreadable/corrupt FracAtlas image(s).")
        fa_df = fa_df.iloc[valid_idx].reset_index(drop=True)
    fa_probs = model.predict(fa_ds, verbose=0).reshape(-1).astype(np.float64)
    fa_pred = (fa_probs >= threshold).astype(int)
    fa_all_m = compute_metrics(fa_df["label"].values, fa_pred, y_prob=fa_probs)

    plot_confusion_matrix(
        fa_df["label"].values,
        fa_pred,
        title="FracAtlas (All) — Confusion Matrix",
        save_path=os.path.join(out_dir, "fracatlas_confusion_matrix.png"),
    )
    plot_roc_curve(
        fa_df["label"].values,
        fa_probs,
        title="FracAtlas (All) — ROC Curve",
        save_path=os.path.join(out_dir, "fracatlas_roc.png"),
    )

    upper_mask = fa_df["upper_limb"].values == 1
    lower_mask = fa_df["lower_limb"].values == 1
    fa_upper_m = compute_metrics(fa_df["label"].values[upper_mask], fa_pred[upper_mask], y_prob=fa_probs[upper_mask])
    fa_lower_m = compute_metrics(fa_df["label"].values[lower_mask], fa_pred[lower_mask], y_prob=fa_probs[lower_mask])

    by_region: Dict[str, Dict[str, float]] = {}
    for col in ("hand", "shoulder", "leg", "hip"):
        mask = fa_df[col].values == 1
        if mask.sum() > 0:
            rm = compute_metrics(fa_df["label"].values[mask], fa_pred[mask], y_prob=fa_probs[mask])
            by_region[col] = {
                "n_images": int(mask.sum()),
                "n_fractured": int(fa_df["label"].values[mask].sum()),
                **{k: round(v, 4) for k, v in rm.items()},
            }

    hw_stats = compute_hardware_confounding(fa_df, fa_probs, threshold=threshold)

    for ds_name, mask, metrics in [
        ("FracAtlas (All)", np.ones(len(fa_df), dtype=bool), fa_all_m),
        ("FracAtlas Upper Limb", upper_mask, fa_upper_m),
        ("FracAtlas Lower Limb", lower_mask, fa_lower_m),
    ]:
        summary_rows.append(
            {
                "dataset": ds_name,
                "n_images": int(mask.sum()),
                "pos_rate": round(float(fa_df["label"].values[mask].mean()), 4),
                "accuracy": round(metrics["accuracy"], 4),
                "normal_recall": round(metrics["normal_recall"], 4),
                "recall": round(metrics["recall"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
                "kappa": round(metrics["kappa"], 4),
                "auc": round(metrics["auc"], 4),
            }
        )

    report_json["fracatlas"] = {
        "n_images": int(len(fa_df)),
        "n_fractured": int(fa_df["label"].sum()),
        "all": fa_all_m,
        "upper_limb_hand_shoulder": {
            "n_images": int(upper_mask.sum()),
            "n_fractured": int(fa_df["label"].values[upper_mask].sum()),
            **fa_upper_m,
        },
        "lower_limb_leg_hip": {
            "n_images": int(lower_mask.sum()),
            "n_fractured": int(fa_df["label"].values[lower_mask].sum()),
            **fa_lower_m,
        },
        "by_region": by_region,
        "hardware_confounding": hw_stats,
    }

    summary_df = pd.DataFrame(summary_rows)
    csv_out = os.path.join(out_dir, "external_summary.csv")
    json_out = os.path.join(out_dir, "external_eval.json")
    plot_out = os.path.join(out_dir, "external_generalization.png")

    summary_df.to_csv(csv_out, index=False)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)
    plot_external_generalization(summary_df, by_region, out_path=plot_out)

    print(f"Saved external generalization results to {out_dir}")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen final model on external datasets")
    parser.add_argument("--config", type=str, default="configs/exp_final.yaml")
    parser.add_argument("--model", type=str, default="models/final_model.keras")
    parser.add_argument("--mura-root", type=str, required=True)
    parser.add_argument("--fracatlas-root", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--out-dir", type=str, default="experiments/external_eval")
    args = parser.parse_args()

    df = run_external_eval(
        config_path=args.config,
        model_path=args.model,
        mura_root=args.mura_root,
        fracatlas_root=args.fracatlas_root,
        threshold=args.threshold,
        out_dir=args.out_dir,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
