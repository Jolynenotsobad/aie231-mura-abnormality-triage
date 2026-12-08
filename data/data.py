"""Data pipeline for MURA abnormality triage (Member 2, Data Engineer).

Main entry point
----------------
    from src.data import get_datasets
    ds = get_datasets(config)
    model.fit(ds.train, validation_data=ds.val, class_weight=ds.class_weights, ...)

What it does
------------
* Reads the MURA CSVs (train_image_paths.csv / valid_image_paths.csv).
* Splits the official *train* set into train / validation BY PATIENT (no leakage).
  The official MURA *valid* set is used as our held-out TEST set (MURA's real test set
  is private). The test set must not be used for model selection today.
* Resizes images and scales pixels to 0..1.
* Computes class weights from the training split only (switchable).
* Applies 2 augmentations (horizontal flip + small rotation) to the training set only
  (switchable).

Config keys (flat, or nested under a ``data:`` section; dict or attribute object)
---------------------------------------------------------------------------------
    data_dir            folder containing MURA-v1.1/ (or the CSVs)      [required]
    image_size          int or [h, w]                                   [224]
    channels            1 or 3 (3 keeps B and C compatible with VGG16)  [3]
    batch_size                                                          [32]
    seed                                                                [42]
    val_fraction        share of patients put in validation             [0.15]
    use_class_weights   true/false                                      [true]
    augment             true/false (training set only)                  [true]
    body_parts          optional list, e.g. ["XR_WRIST"] to run faster  [all]

CLI leakage check:  python -m src.data --config configs/model_a.yaml
"""
from __future__ import annotations

import argparse
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

AUTOTUNE = tf.data.AUTOTUNE
CLASS_NAMES = ["normal", "abnormal"]  # label 0 / label 1
_PATIENT_RE = re.compile(r"(XR_[A-Z]+)[/\\](patient\d+)")


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
def _lookup(obj, key):
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _get(config, key, default=None):
    """Look for ``key`` under config['data'] first, then at the top level."""
    for scope in (_lookup(config, "data"), config):
        val = _lookup(scope, key)
        if val is not None:
            return val
    return default


def _image_size(config) -> tuple[int, int]:
    size = _get(config, "image_size", 224)
    if isinstance(size, int):
        return (size, size)
    return (int(size[0]), int(size[1]))


# --------------------------------------------------------------------------- #
# Reading the MURA file lists
# --------------------------------------------------------------------------- #
def _find_csv(root: Path, name: str) -> Path | None:
    for cand in (root / "MURA-v1.1" / name, root / name):
        if cand.exists():
            return cand
    return None


def _read_split(root: Path, csv_name: str, glob_dir: str) -> pd.DataFrame:
    """Return a DataFrame: path, label, body_part, patient_id."""
    csv = _find_csv(root, csv_name)
    if csv is not None:
        rel = pd.read_csv(csv, header=None)[0].astype(str).str.strip().tolist()
        # CSV paths look like "MURA-v1.1/train/XR_WRIST/patient00001/study1_positive/image1.png"
        # Find which base folder makes them resolve.
        bases = [root, csv.parent, csv.parent.parent]
        base = next((b for b in bases if rel and (b / rel[0]).exists()), None)
        if base is None:
            raise FileNotFoundError(
                f"Found {csv} but its image paths do not resolve under {root}. "
                "Check data_dir (it should contain the MURA-v1.1 folder)."
            )
        paths = [str(base / r) for r in rel]
    else:  # fallback: scan the folder
        paths = sorted(str(p) for p in root.rglob("*.png") if f"/{glob_dir}/" in p.as_posix())
        if not paths:
            raise FileNotFoundError(f"No {csv_name} and no images under '{glob_dir}' in {root}")

    rows = []
    for p in paths:
        m = _PATIENT_RE.search(p)
        if m is None:
            continue  # not a MURA-style path
        body_part, patient = m.groups()
        rows.append(
            {
                "path": p,
                "label": 1 if "positive" in p else 0,  # study folder ends _positive / _negative
                "body_part": body_part,
                # patient key = body part + patient folder, so it is unique across the dataset
                "patient_id": f"{body_part}/{patient}",
            }
        )
    if not rows:
        raise ValueError(f"No MURA-style image paths found for {csv_name}")
    return pd.DataFrame(rows)


def split_by_patient(df: pd.DataFrame, val_fraction: float, seed: int):
    """Patient-level split, roughly stratified by label. Never splits one patient."""
    n_splits = max(2, int(round(1.0 / val_fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(df, df["label"], groups=df["patient_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def load_splits(config) -> dict[str, pd.DataFrame]:
    """Build the train/val/test file lists (no tensors yet)."""
    data_dir = _get(config, "data_dir")
    if data_dir is None:
        raise KeyError("config needs 'data_dir' (folder that contains MURA-v1.1/)")
    root = Path(data_dir)
    seed = int(_get(config, "seed", 42))
    val_fraction = float(_get(config, "val_fraction", 0.15))
    parts = _get(config, "body_parts")

    full_train = _read_split(root, "train_image_paths.csv", "train")
    try:
        test = _read_split(root, "valid_image_paths.csv", "valid")
    except FileNotFoundError:
        test = None

    if parts:
        full_train = full_train[full_train["body_part"].isin(parts)].reset_index(drop=True)
        if test is not None:
            test = test[test["body_part"].isin(parts)].reset_index(drop=True)

    train, val = split_by_patient(full_train, val_fraction, seed)
    splits = {"train": train, "val": val}
    if test is not None:
        splits["test"] = test
    check_no_leakage(splits)  # fail loudly if anything is wrong
    return splits


# --------------------------------------------------------------------------- #
# Leakage check
# --------------------------------------------------------------------------- #
def check_no_leakage(splits: Mapping[str, pd.DataFrame]) -> str:
    """Assert that no patient (and no image) appears in two splits. Returns a text report."""
    lines = ["Leakage check (patient-level)", "=" * 30]
    problems = []
    for name, df in splits.items():
        lines.append(
            f"{name:<5} images={len(df):>6}  patients={df['patient_id'].nunique():>5}  "
            f"abnormal={df['label'].mean():.1%}"
        )
    for a, b in combinations(splits, 2):
        shared_p = set(splits[a]["patient_id"]) & set(splits[b]["patient_id"])
        shared_i = set(splits[a]["path"]) & set(splits[b]["path"])
        lines.append(f"{a} & {b}: shared patients={len(shared_p)}, shared images={len(shared_i)}")
        if shared_p:
            problems.append(f"{len(shared_p)} patient(s) in both {a} and {b}, e.g. {sorted(shared_p)[:3]}")
        if shared_i:
            problems.append(f"{len(shared_i)} image(s) in both {a} and {b}")
    if problems:
        raise AssertionError("DATA LEAKAGE: " + "; ".join(problems))
    lines.append("RESULT: PASS - no patient appears in two splits.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Class weights
# --------------------------------------------------------------------------- #
def compute_class_weights(labels) -> dict[int, float]:
    """Balanced weights n / (n_classes * count_c), computed on the training split only."""
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    return {int(c): float(n / (len(classes) * k)) for c, k in zip(classes, counts)}


# --------------------------------------------------------------------------- #
# tf.data pipeline
# --------------------------------------------------------------------------- #
def _make_loader(size, channels):
    def load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=channels, expand_animations=False)
        img.set_shape([None, None, channels])
        img = tf.image.resize(img, size)          # float32, 0..255
        img = tf.cast(img, tf.float32) / 255.0    # scale to 0..1
        return img, tf.cast(label, tf.float32)

    return load


def _make_augmenter(seed: int):
    """Augmentation 1: horizontal flip. Augmentation 2: rotation of about +/-14 degrees."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.04, fill_mode="constant", fill_value=0.0, seed=seed),
        ],
        name="augmentation",
    )


def _build_dataset(df, *, size, channels, batch_size, seed, training, augment):
    ds = tf.data.Dataset.from_tensor_slices((df["path"].tolist(), df["label"].to_numpy(np.int32)))
    if training:
        ds = ds.shuffle(min(len(df), 4096), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_make_loader(size, channels), num_parallel_calls=AUTOTUNE)
    if training and augment:  # augmentation: training set ONLY
        aug = _make_augmenter(seed)
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    # val/test are never shuffled, so predictions line up with the DataFrame row order
    return ds.batch(batch_size).prefetch(AUTOTUNE)


@dataclass
class Datasets:
    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset | None
    class_weights: dict | None          # None when use_class_weights is false
    frames: dict = field(default_factory=dict)   # file lists; row order == val/test order
    info: dict = field(default_factory=dict)


def get_datasets(config) -> Datasets:
    """Load MURA and return train / validation / test tf.data datasets.

    Each batch is (images float32 in [0,1] with shape (B,H,W,C), labels float32 0/1).
    """
    size = _image_size(config)
    channels = int(_get(config, "channels", 3))
    batch_size = int(_get(config, "batch_size", 32))
    seed = int(_get(config, "seed", 42))
    use_cw = bool(_get(config, "use_class_weights", True))
    augment = bool(_get(config, "augment", True))

    tf.keras.utils.set_random_seed(seed)
    splits = load_splits(config)

    common = dict(size=size, channels=channels, batch_size=batch_size, seed=seed)
    train = _build_dataset(splits["train"], training=True, augment=augment, **common)
    val = _build_dataset(splits["val"], training=False, augment=False, **common)
    test = (
        _build_dataset(splits["test"], training=False, augment=False, **common)
        if "test" in splits
        else None
    )

    weights_all = compute_class_weights(splits["train"]["label"])
    info = {
        "class_names": CLASS_NAMES,
        "image_size": size,
        "channels": channels,
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]) if "test" in splits else 0,
        "class_weights_computed": weights_all,
        "use_class_weights": use_cw,
        "augment": augment,
    }
    return Datasets(train, val, test, weights_all if use_cw else None, splits, info)


# --------------------------------------------------------------------------- #
# CLI: python -m src.data --config configs/model_a.yaml
# --------------------------------------------------------------------------- #
def _main():
    import yaml

    ap = argparse.ArgumentParser(description="Run the patient-leakage check and print split stats.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="experiments/leakage_check.txt")
    args = ap.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    splits = load_splits(config)  # raises AssertionError on leakage
    report = check_no_leakage(splits)
    print(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    _main()
